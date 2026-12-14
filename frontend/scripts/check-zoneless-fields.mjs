#!/usr/bin/env node
/**
 * The "zoneless field writes" gate (#5794).
 *
 * Under zoneless change detection a view refreshes only when something
 * notifies it (docs/FRONTEND.md §5). A plain field that a template reads and
 * an async callback assigns notifies nobody, so the value changes and the DOM
 * does not until some unrelated click repaints it. Component specs that feed
 * synchronous `of(...)` fakes run the callback inside a change-detection pass
 * that is already happening, so Vitest never sees the stale view. This scan
 * catches the pattern statically instead.
 *
 * What it reports, per `@Component` class under frontend/src (specs excluded):
 *
 *   a write (`this.x = …`, `this.x += …`, `this.x++`) to a member the template
 *   reads, inside an async callback, when that callback never notifies.
 *
 * - **Template reads** come from Angular's own template parser (the
 *   `@angular/compiler` the build uses): every name a binding, interpolation or
 *   control-flow block reads, plus the component's host bindings and
 *   `@HostBinding` members. Event handlers are writes, not reads, and are left
 *   out. The reads are closed over the class: a getter, method or property
 *   initializer the template reads makes every `this.y` it reads template-read
 *   too.
 * - **Async callbacks** are functions handed to `subscribe` (observer objects
 *   included), `then`/`catch`/`finally`, `setTimeout`/`setInterval`,
 *   `requestAnimationFrame`/`requestIdleCallback`, `queueMicrotask`,
 *   `addEventListener`, an RxJS operator inside `.pipe(…)`, a `new …Observer`,
 *   or an `x.onfoo =` handler; a method passed by reference (`this.onData`,
 *   `this.onData.bind(this)`) to any of those; and the part of an `async`
 *   function after its first `await`. Writes made by a method the callback
 *   calls (`this.applyState(s)`) count, and are reported at the call.
 * - **Notifying** means the callback calls `markForCheck()` or
 *   `detectChanges()`, directly or through a method it calls. That is the
 *   sanctioned imperative path; a signal is the preferred one, and a write to a
 *   signal is not a plain-field write at all.
 *
 * A deliberate exception is marked beside its code:
 *
 *     this.handle = id;  // zoneless-ok: only read by ngOnDestroy, never rendered
 *
 *     // zoneless-ok: emitted synchronously from this view's own (click)
 *     .subscribe((v) => (this.value = v));
 *
 * A marker sharing its line with code covers that line; a marker on a line of
 * its own covers the line below. A marker must give a reason, and a marker that
 * excuses nothing fails the gate, so markers cannot outlive their code.
 *
 * Every run first checks itself against the fixtures in SELF_TEST, so a parser
 * upgrade that silently stops seeing reads fails loudly instead of going green.
 *
 * Usage (from anywhere; module resolution follows this file to
 * frontend/node_modules):
 *
 *     node frontend/scripts/check-zoneless-fields.mjs
 *
 * Exit 0 with a one-line summary when clean; otherwise every finding as
 * `path:line: …`, a fix-it hint, and exit 1.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';
import * as ng from '@angular/compiler';

const FRONTEND = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const REPO = path.resolve(FRONTEND, '..');
const SRC = path.join(FRONTEND, 'src');

/** Callees whose function arguments run later, outside any change-detection pass. */
const ASYNC_CALLEES = new Set([
  'subscribe',
  'then',
  'catch',
  'finally',
  'setTimeout',
  'setInterval',
  'requestAnimationFrame',
  'requestIdleCallback',
  'queueMicrotask',
  'addEventListener',
]);
/** Calls that schedule a refresh of this view. */
const NOTIFY_CALLS = new Set(['markForCheck', 'detectChanges']);
const MARKER_RE = /\/\/\s*zoneless-ok\b(?<rest>.*)$/;

// ---------------------------------------------------------------------------
// Small AST helpers
// ---------------------------------------------------------------------------

function calleeName(call) {
  const e = call.expression;
  if (ts.isPropertyAccessExpression(e)) return e.name.text;
  if (ts.isIdentifier(e)) return e.text;
  return null;
}

/** `this.<name>` → name, else null. */
function thisMember(node) {
  if (node && ts.isPropertyAccessExpression(node) && node.expression.kind === ts.SyntaxKind.ThisKeyword) {
    return node.name.text;
  }
  return null;
}

function isFunctionLike(node) {
  return (
    ts.isArrowFunction(node) ||
    ts.isFunctionExpression(node) ||
    ts.isFunctionDeclaration(node) ||
    ts.isMethodDeclaration(node) ||
    ts.isGetAccessor(node) ||
    ts.isSetAccessor(node) ||
    ts.isConstructorDeclaration(node)
  );
}

function isAssignmentOperator(kind) {
  return kind >= ts.SyntaxKind.FirstAssignment && kind <= ts.SyntaxKind.LastAssignment;
}

/** The member a node writes (`this.x = …`, `this.x += …`, `this.x++`), else null. */
function writtenMember(node) {
  if (ts.isBinaryExpression(node) && isAssignmentOperator(node.operatorToken.kind)) {
    return thisMember(node.left);
  }
  if (
    (ts.isPrefixUnaryExpression(node) || ts.isPostfixUnaryExpression(node)) &&
    (node.operator === ts.SyntaxKind.PlusPlusToken || node.operator === ts.SyntaxKind.MinusMinusToken)
  ) {
    return thisMember(node.operand);
  }
  return null;
}

/** True when `access` (a `this.x`) is the target of a plain `=`, i.e. not a read. */
function isPlainAssignmentTarget(access) {
  const p = access.parent;
  return ts.isBinaryExpression(p) && p.left === access && p.operatorToken.kind === ts.SyntaxKind.EqualsToken;
}

/**
 * If `expr` sits where its value is called back asynchronously, a short label
 * for that place (`subscribe`, `pipe(tap)`, `setTimeout`, …); else null.
 */
function asyncSlot(expr) {
  const p = expr.parent;
  if (!p) return null;
  if (ts.isCallExpression(p) && p.arguments.includes(expr)) {
    const name = calleeName(p);
    if (ASYNC_CALLEES.has(name)) return name;
    const outer = p.parent;
    if (outer && ts.isCallExpression(outer) && outer.arguments.includes(p) && calleeName(outer) === 'pipe') {
      return `pipe(${name ?? '…'})`;
    }
    return null;
  }
  // An observer object: `.subscribe({ next: (v) => …, error() { … } })`.
  const inObserver = (obj) =>
    ts.isObjectLiteralExpression(obj) &&
    ts.isCallExpression(obj.parent) &&
    obj.parent.arguments.includes(obj) &&
    calleeName(obj.parent) === 'subscribe';
  if (ts.isPropertyAssignment(p) && p.initializer === expr && inObserver(p.parent)) {
    return `subscribe(${p.name.getText()})`;
  }
  if (ts.isMethodDeclaration(expr) && inObserver(p)) return `subscribe(${expr.name.getText()})`;
  if (ts.isNewExpression(p) && p.arguments?.includes(expr) && /Observer$/.test(p.expression.getText())) {
    return `new ${p.expression.getText()}`;
  }
  if (
    ts.isBinaryExpression(p) &&
    p.right === expr &&
    p.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
    ts.isPropertyAccessExpression(p.left) &&
    /^on[a-z]+$/.test(p.left.name.text)
  ) {
    return p.left.name.text;
  }
  return null;
}

/** `this.m` or `this.m.bind(…)` → m, else null. */
function memberReference(expr) {
  const direct = thisMember(expr);
  if (direct) return direct;
  if (
    ts.isCallExpression(expr) &&
    ts.isPropertyAccessExpression(expr.expression) &&
    expr.expression.name.text === 'bind'
  ) {
    return thisMember(expr.expression.expression);
  }
  return null;
}

// ---------------------------------------------------------------------------
// Template reads
// ---------------------------------------------------------------------------

class ReadCollector extends ng.CombinedRecursiveAstVisitor {
  constructor() {
    super();
    this.reads = new Set();
  }
  // An event handler runs on the event and writes; it is not evaluated as part
  // of rendering, so nothing it names is a template read.
  visitBoundEvent() {}
  visitPropertyRead(ast, context) {
    if (ast.receiver instanceof ng.ImplicitReceiver) this.reads.add(ast.name);
    return super.visitPropertyRead(ast, context);
  }
  visitSafePropertyRead(ast, context) {
    if (ast.receiver instanceof ng.ImplicitReceiver) this.reads.add(ast.name);
    return super.visitSafePropertyRead(ast, context);
  }
}

/** Names a template reads, or throws with the parser's errors. */
function templateReads(template, url) {
  const parsed = ng.parseTemplate(template, url, { preserveWhitespaces: false });
  if (parsed.errors?.length) {
    throw new Error(parsed.errors.map((e) => e.msg ?? String(e)).join('; '));
  }
  const collector = new ReadCollector();
  for (const node of parsed.nodes) node.visit(collector);
  return collector.reads;
}

function escapeAttribute(text) {
  return text.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');
}

// ---------------------------------------------------------------------------
// One source file
// ---------------------------------------------------------------------------

function stringValue(node) {
  if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) return node.text;
  return null;
}

/**
 * Analyse one TypeScript source. `readTemplateUrl(rel)` returns the text of a
 * `templateUrl` relative to the source. Returns
 * `{ components, findings: [{line, message}], problems: [{line, message}] }`.
 */
export function analyzeSource(fileName, source, readTemplateUrl) {
  const sf = ts.createSourceFile(fileName, source, ts.ScriptTarget.Latest, true);
  const lineOf = (node) => sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1;
  const findings = [];
  const problems = [];
  let components = 0;

  for (const cls of sf.statements) {
    if (!ts.isClassDeclaration(cls)) continue;
    const decorator = (ts.getDecorators(cls) ?? []).find(
      (d) => ts.isCallExpression(d.expression) && d.expression.expression.getText(sf) === 'Component',
    );
    if (!decorator) continue;
    components += 1;
    const className = cls.name?.text ?? '(anonymous)';

    // -- what the template and host bindings read ---------------------------
    const seeds = new Set();
    const meta = decorator.expression.arguments[0];
    if (meta && ts.isObjectLiteralExpression(meta)) {
      for (const prop of meta.properties) {
        if (!ts.isPropertyAssignment(prop)) continue;
        const key = prop.name.getText(sf);
        let template = null;
        let url = fileName;
        if (key === 'template') {
          template = stringValue(prop.initializer);
          if (template === null) {
            problems.push({ line: lineOf(prop), message: `${className}: a computed inline template can't be scanned` });
          }
        } else if (key === 'templateUrl') {
          const rel = stringValue(prop.initializer);
          url = rel ?? fileName;
          try {
            template = readTemplateUrl(rel);
          } catch (err) {
            problems.push({ line: lineOf(prop), message: `${className}: can't read templateUrl ${rel}: ${err.message}` });
          }
        } else if (key === 'host' && ts.isObjectLiteralExpression(prop.initializer)) {
          for (const binding of prop.initializer.properties) {
            if (!ts.isPropertyAssignment(binding)) continue;
            const name = stringValue(binding.name) ?? binding.name.getText(sf);
            const value = stringValue(binding.initializer);
            if (!name.startsWith('[') || value === null) continue;
            template = `<x ${name}="${escapeAttribute(value)}"></x>`;
            url = `${fileName} host ${name}`;
            try {
              for (const r of templateReads(template, url)) seeds.add(r);
            } catch (err) {
              problems.push({ line: lineOf(binding), message: `${className}: host binding ${name} does not parse: ${err.message}` });
            }
            template = null;
          }
        }
        if (template !== null) {
          try {
            for (const r of templateReads(template, url)) seeds.add(r);
          } catch (err) {
            problems.push({ line: lineOf(prop), message: `${className}: template does not parse: ${err.message}` });
          }
        }
      }
    }

    // -- the class's members -------------------------------------------------
    /** name -> member nodes (a get/set pair shares a name). */
    const members = new Map();
    for (const m of cls.members) {
      if (!m.name || !(ts.isIdentifier(m.name) || ts.isPrivateIdentifier(m.name))) continue;
      const name = m.name.text;
      if (!members.has(name)) members.set(name, []);
      members.get(name).push(m);
      const hostBinding = (ts.getDecorators(m) ?? []).some(
        (d) => ts.isCallExpression(d.expression) && d.expression.expression.getText(sf) === 'HostBinding',
      );
      if (hostBinding) seeds.add(name);
    }
    /** The function a member runs when called, if it is callable. */
    const callableBody = (name) => {
      for (const m of members.get(name) ?? []) {
        if (ts.isMethodDeclaration(m) && m.body) return m;
        if (ts.isPropertyDeclaration(m) && m.initializer && (ts.isArrowFunction(m.initializer) || ts.isFunctionExpression(m.initializer))) {
          return m.initializer;
        }
      }
      return null;
    };
    const setterOf = (name) => (members.get(name) ?? []).find((m) => ts.isSetAccessor(m) && m.body) ?? null;

    // Close the reads over getters, methods and initializers the template reads.
    const bound = new Set();
    const pending = [...seeds];
    while (pending.length) {
      const name = pending.pop();
      if (bound.has(name)) continue;
      bound.add(name);
      for (const m of members.get(name) ?? []) {
        if (ts.isSetAccessor(m)) continue;
        const scope = ts.isPropertyDeclaration(m) ? m.initializer : m.body;
        if (!scope) continue;
        (function visit(node) {
          const read = thisMember(node);
          if (read && !isPlainAssignmentTarget(node)) pending.push(read);
          ts.forEachChild(node, visit);
        })(scope);
      }
    }

    // -- effects of running a stretch of code synchronously ------------------
    // Walks `scope`, skipping nested async callbacks (they are their own roots)
    // and, when `after` is given, anything that starts before that position.
    // Returns { writes: [{field, node}], calls: [{member, node}], notifies }.
    const scanScope = (scope, after = -1) => {
      const out = { writes: [], calls: [], notifies: false };
      (function visit(node) {
        if (node !== scope && isFunctionLike(node) && asyncSlot(node)) return;
        if (node !== scope && memberReference(node) && asyncSlot(node)) return;
        const inRange = node.getStart(sf) > after;
        if (inRange) {
          const field = writtenMember(node);
          if (field) {
            const setter = setterOf(field);
            if (setter) out.calls.push({ member: field, node, setter: true });
            else out.writes.push({ field, node });
          }
          if (ts.isCallExpression(node)) {
            if (NOTIFY_CALLS.has(calleeName(node))) out.notifies = true;
            const called = thisMember(node.expression);
            if (called && callableBody(called)) out.calls.push({ member: called, node });
          }
        }
        ts.forEachChild(node, visit);
      })(scope);
      return out;
    };

    /** Everything calling member `name` writes (transitively), and whether it notifies. */
    const memberEffectsCache = new Map();
    const memberEffects = (name, viaSetter, seen = new Set()) => {
      const key = `${viaSetter ? 'set ' : ''}${name}`;
      if (memberEffectsCache.has(key)) return memberEffectsCache.get(key);
      if (seen.has(key)) return { writes: [], notifies: false };
      seen.add(key);
      const body = viaSetter ? setterOf(name)?.body : callableBody(name);
      const result = { writes: [], notifies: false };
      if (body) {
        const own = scanScope(body);
        result.notifies = own.notifies;
        for (const w of own.writes) result.writes.push({ field: w.field, via: name });
        for (const c of own.calls) {
          const inner = memberEffects(c.member, c.setter, seen);
          result.notifies ||= inner.notifies;
          for (const w of inner.writes) result.writes.push({ field: w.field, via: `${name} → ${w.via}` });
        }
      }
      memberEffectsCache.set(key, result);
      return result;
    };

    // -- the async roots, and what each one writes ----------------------------
    const report = (node, field, kind, via) => {
      const how = via ? `this.${via}() writes this.${field}` : `this.${field} is written`;
      const where = kind === 'await' ? 'after an await' : `in an async ${kind} callback`;
      findings.push({
        line: lineOf(node),
        message: `${className}: ${how} ${where} with no change-detection notification, but the template reads it`,
      });
    };
    const checkRoot = (kind, effects, siteFor) => {
      if (effects.notifies) return;
      const seen = new Set();
      for (const w of effects.writes) {
        if (!bound.has(w.field)) continue;
        const site = siteFor(w);
        const key = `${site.pos}:${w.field}`;
        if (seen.has(key)) continue;
        seen.add(key);
        report(site, w.field, kind, w.via);
      }
    };
    /** A callback scope: its own writes, plus those of the members it calls. */
    const rootEffects = (scope, after = -1) => {
      const own = scanScope(scope, after);
      const effects = { writes: own.writes.map((w) => ({ ...w, site: w.node })), notifies: own.notifies };
      for (const c of own.calls) {
        const inner = memberEffects(c.member, c.setter);
        effects.notifies ||= inner.notifies;
        for (const w of inner.writes) effects.writes.push({ field: w.field, via: w.via, site: c.node });
      }
      return effects;
    };

    (function visit(node) {
      const kind = asyncSlot(node);
      if (kind && isFunctionLike(node)) {
        checkRoot(kind, rootEffects(node.body ?? node), (w) => w.site);
      } else if (kind && memberReference(node)) {
        const name = memberReference(node);
        if (callableBody(name)) {
          const inner = memberEffects(name, false);
          checkRoot(kind, { writes: inner.writes, notifies: inner.notifies }, () => node);
        }
      }
      // The continuation of an async function: everything after its first await.
      if (isFunctionLike(node) && node.body && node.modifiers?.some((m) => m.kind === ts.SyntaxKind.AsyncKeyword)) {
        let firstAwait = null;
        (function find(n) {
          if (firstAwait) return;
          if (n !== node && isFunctionLike(n)) return;
          if (ts.isAwaitExpression(n) || (ts.isForOfStatement(n) && n.awaitModifier)) {
            firstAwait = n;
            return;
          }
          ts.forEachChild(n, find);
        })(node.body);
        if (firstAwait) {
          // Nested functions stay their own: only this function's continuation.
          const effects = rootEffects(node.body, firstAwait.getEnd());
          checkRoot('await', effects, (w) => w.site);
        }
      }
      ts.forEachChild(node, visit);
    })(cls);
  }

  // -- exception markers ------------------------------------------------------
  const lines = source.split('\n');
  const markers = [];
  lines.forEach((text, i) => {
    const match = MARKER_RE.exec(text);
    if (!match) return;
    const ownLine = text.slice(0, match.index).trim() === '';
    markers.push({ line: i + 1, target: ownLine ? i + 2 : i + 1, rest: match.groups.rest, used: false });
  });
  const unexcused = [];
  for (const f of findings) {
    const marker = markers.find((m) => m.target === f.line);
    if (marker) marker.used = true;
    else unexcused.push(f);
  }
  for (const m of markers) {
    const reason = m.rest.replace(/^\s*:?\s*/, '').trim();
    if (!/^\s*:/.test(m.rest) || !reason) {
      problems.push({ line: m.line, message: 'zoneless-ok marker gives no reason; write `// zoneless-ok: <why>`' });
    } else if (!m.used) {
      problems.push({
        line: m.line,
        message: `zoneless-ok marker is stale: no unnotified write on line ${m.target} to excuse`,
      });
    }
  }
  unexcused.sort((a, b) => a.line - b.line);
  problems.sort((a, b) => a.line - b.line);
  return { components, findings: unexcused, problems };
}

// ---------------------------------------------------------------------------
// Self-test: the checker must still see what it exists to see.
// ---------------------------------------------------------------------------

const cmp = (template, body, extraMeta = '') =>
  `import { Component } from '@angular/core';\n` +
  `@Component({ selector: 'x-t', template: \`${template}\`${extraMeta} })\n` +
  `export class T {\n${body}\n}\n`;

export const SELF_TEST = [
  {
    name: 'subscribe callback writes a rendered field',
    source: cmp('{{ count }}', `count = 0;\nload() { this.api.get().subscribe((n) => { this.count = n; }); }`),
    findings: 1,
  },
  {
    name: 'markForCheck in the callback notifies',
    source: cmp('{{ count }}', `count = 0;\nload() { this.api.get().subscribe((n) => { this.count = n; this.cdr.markForCheck(); }); }`),
    findings: 0,
  },
  {
    name: 'a field the template never reads is fine',
    source: cmp('{{ other }}', `count = 0;\nload() { this.api.get().subscribe((n) => (this.count = n)); }`),
    findings: 0,
  },
  {
    name: 'a field only an event handler names is not a read',
    source: cmp('<b (click)="count = 1">x</b>', `count = 0;\nload() { this.api.get().subscribe((n) => (this.count = n)); }`),
    findings: 0,
  },
  {
    name: 'a getter the template reads makes its fields rendered',
    source: cmp(
      '@if (ready) { x }',
      `items: number[] = [];\nget ready() { return this.items.length > 0; }\nload() { this.api.get().subscribe((v) => (this.items = v)); }`,
    ),
    findings: 1,
  },
  {
    name: 'a method the callback calls writes the field',
    source: cmp(
      '{{ total }}',
      `total = 0;\nprivate apply(v) { this.total = v; }\nload() { this.api.get().subscribe((v) => this.apply(v)); }`,
    ),
    findings: 1,
  },
  {
    name: 'a method that notifies covers the callback',
    source: cmp(
      '{{ total }}',
      `total = 0;\nprivate apply(v) { this.total = v; this.cdr.markForCheck(); }\nload() { this.api.get().subscribe((v) => this.apply(v)); }`,
    ),
    findings: 0,
  },
  {
    name: 'observer object, timer, promise and pipe operator',
    source: cmp(
      '{{ a }} {{ b }} {{ c }} {{ d }}',
      `a = 0; b = 0; c = 0; d = 0;\n` +
        `load() {\n` +
        `  this.api.get().subscribe({ next: (v) => (this.a = v) });\n` +
        `  setTimeout(() => { this.b++; }, 10);\n` +
        `  fetch('x').then(() => { this.c = 1; });\n` +
        `  this.api.get().pipe(tap(() => (this.d = 2))).subscribe();\n` +
        `}`,
    ),
    findings: 4,
  },
  {
    name: 'a method passed by reference',
    source: cmp(
      '{{ hidden }}',
      `hidden = false;\nprivate onVis = () => { this.hidden = document.hidden; };\ninit() { document.addEventListener('visibilitychange', this.onVis); }`,
    ),
    findings: 1,
  },
  {
    name: 'the continuation of an async method',
    source: cmp('{{ rows }}', `rows = [];\nasync load() { this.rows = []; const r = await fetchRows(); this.rows = r; }`),
    findings: 1,
  },
  {
    name: 'a host binding is a read',
    source: cmp('x', `busy = false;\nload() { this.api.get().subscribe(() => (this.busy = true)); }`, `, host: { '[class.busy]': 'busy' }`),
    findings: 1,
  },
  {
    name: 'a signal write is not a plain-field write',
    source: cmp('{{ count() }}', `count = signal(0);\nload() { this.api.get().subscribe((n) => this.count.set(n)); }`),
    findings: 0,
  },
  {
    name: 'a marker excuses its line',
    source: cmp(
      '{{ count }}',
      `count = 0;\nload() {\n  // zoneless-ok: fixture\n  this.api.get().subscribe((n) => (this.count = n));\n}`,
    ),
    findings: 0,
  },
  {
    name: 'a stale marker and a reasonless one are problems',
    source: cmp('{{ count }}', `count = 0; // zoneless-ok: nothing here\nother = 1; // zoneless-ok`),
    findings: 0,
    problems: 2,
  },
];

function runSelfTest() {
  const failures = [];
  for (const c of SELF_TEST) {
    const result = analyzeSource('self-test.ts', c.source, () => {
      throw new Error('no templateUrl in fixtures');
    });
    const wantProblems = c.problems ?? 0;
    if (result.findings.length !== c.findings || result.problems.length !== wantProblems) {
      failures.push(
        `  ${c.name}: expected ${c.findings} finding(s) and ${wantProblems} problem(s), got ` +
          `${result.findings.length} and ${result.problems.length}` +
          [...result.findings, ...result.problems].map((f) => `\n      line ${f.line}: ${f.message}`).join(''),
      );
    }
  }
  return failures;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

function sourceFiles(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name !== 'node_modules') sourceFiles(full, out);
    } else if (entry.name.endsWith('.ts') && !entry.name.endsWith('.spec.ts') && !entry.name.endsWith('.d.ts')) {
      out.push(full);
    }
  }
  return out.sort();
}

function main() {
  const selfTestFailures = runSelfTest();
  if (selfTestFailures.length) {
    console.log('The zoneless field-write checker failed its own self-test, so its verdict on the tree');
    console.log('cannot be trusted (an @angular/compiler or typescript upgrade is the usual cause):');
    for (const f of selfTestFailures) console.log(f);
    process.exit(1);
  }

  let components = 0;
  const findings = [];
  const problems = [];
  for (const file of sourceFiles(SRC)) {
    const source = fs.readFileSync(file, 'utf8');
    if (!source.includes('@Component') && !source.includes('zoneless-ok')) continue;
    const rel = path.relative(REPO, file);
    const result = analyzeSource(file, source, (url) => fs.readFileSync(path.resolve(path.dirname(file), url), 'utf8'));
    components += result.components;
    for (const f of result.findings) findings.push(`${rel}:${f.line}: ${f.message}`);
    for (const p of result.problems) problems.push(`${rel}:${p.line}: ${p.message}`);
  }

  if (findings.length) {
    console.log(`Plain template-read fields written in async callbacks (${findings.length}):`);
    for (const f of findings) console.log(`  ${f}`);
    console.log('');
    console.log('Nothing notifies change detection, so the view stays stale until something else repaints it.');
    console.log('Make the field a signal (docs/FRONTEND.md §5), or call markForCheck() in the callback.');
    console.log('A deliberate exception takes `// zoneless-ok: <why>` on its line or the line above.');
  }
  if (problems.length) {
    if (findings.length) console.log('');
    console.log(`Broken zoneless-ok markers or unreadable templates (${problems.length}):`);
    for (const p of problems) console.log(`  ${p}`);
  }
  if (findings.length || problems.length) process.exit(1);
  console.log(
    `zoneless field writes: ${components} components scanned, none unnotified ` +
      `(self-test: ${SELF_TEST.length} cases passed)`,
  );
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
