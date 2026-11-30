import { DOCUMENT, DestroyRef, EnvironmentProviders, inject, provideEnvironmentInitializer } from '@angular/core';

/**
 * Show the whole of any text cut off with an ellipsis when the pointer rests
 * on it (#5725).
 *
 * A label ellipsized by CSS (`text-overflow: ellipsis`, or a
 * `-webkit-line-clamp` block) hides the rest of its words, and the user has no
 * way to read them. So one app-wide `mouseover` listener checks what the
 * pointer has just entered: when it is truncated text with no `title` of its
 * own, the listener gives it its full text as a `title`, and the browser's own
 * tooltip shows it. Text that fits gets nothing, so a label that is already
 * whole is not echoed back on hover.
 *
 * One listener rather than a `title` per template covers every ellipsized
 * label, including ones added later, and it decides on what is actually cut
 * off at the moment of hovering, which a template cannot know. Chromium reads
 * the tooltip after the `mouseover` listeners for that same pointer move have
 * run, so the `title` set here is the one it shows.
 *
 * A `title` the template sets is left alone: it is the author's chosen hover
 * text (`vt-job-progress` puts a summary of the whole job there). A title this
 * listener set is updated or taken back on the next hover, as the text or the
 * room it has changes.
 */
export function provideOverflowTitles(): EnvironmentProviders {
  return provideEnvironmentInitializer(() => {
    const stop = installOverflowTitles(inject(DOCUMENT));
    inject(DestroyRef).onDestroy(stop);
  });
}

/** Listen for hovers on *doc*; returns the function that stops listening. */
export function installOverflowTitles(doc: Document): () => void {
  const onOver = (event: Event): void => {
    if (event.target instanceof Element) syncOverflowTitle(event.target);
  };
  // Capture, so a component that stops the event's propagation still gets its tooltip.
  doc.addEventListener('mouseover', onOver, { capture: true, passive: true });
  return () => doc.removeEventListener('mouseover', onOver, { capture: true });
}

/** The title this module set on an element, and the `title` attribute it replaced. */
interface AutoTitle {
  text: string;
  replaced: string | null;
}

const autoTitles = new WeakMap<Element, AutoTitle>();

/**
 * Give the ellipsized text that *target* is part of its full text as a
 * `title` when it is cut off, or take back a title set earlier once it no
 * longer is. Exported for tests; the listener above is the only caller.
 */
export function syncOverflowTitle(target: Element): void {
  const el = ellipsizedBlock(target);
  if (!el) return;
  const current = el.getAttribute('title');
  const auto = autoTitles.get(el);
  const ours = auto !== undefined && current === auto.text;
  // The template's own title wins. An empty one only stops a tooltip being
  // inherited from an ancestor, so the full text may still take its place.
  if (current && !ours) return;
  const text = isTruncated(el) ? fullText(el) : '';
  if (text) {
    if (text !== current) el.setAttribute('title', text);
    autoTitles.set(el, { text, replaced: ours ? auto.replaced : current });
  } else if (ours) {
    if (auto.replaced === null) el.removeAttribute('title');
    else el.setAttribute('title', auto.replaced);
    autoTitles.delete(el);
  }
}

/**
 * The element whose text overflow *target* is subject to: *target* itself or
 * the nearest block holding it, when that block ellipsizes its text.
 *
 * `text-overflow` and `line-clamp` act on the inline content of the block
 * they are set on, so the search climbs only through inline ancestors and
 * stops at the first block, whether that block ellipsizes or not.
 */
function ellipsizedBlock(target: Element): Element | null {
  const view = target.ownerDocument.defaultView;
  if (!view) return null;
  for (let el: Element | null = target; el; el = el.parentElement) {
    const style = view.getComputedStyle(el);
    if (style.textOverflow === 'ellipsis' || clampsLines(style)) return el;
    // An unset display is the initial value, inline (jsdom reports it empty).
    const display = style.display || 'inline';
    if (display !== 'inline' && display !== 'contents') return null;
  }
  return null;
}

function clampsLines(style: CSSStyleDeclaration): boolean {
  const clamp = style.getPropertyValue('-webkit-line-clamp') || style.getPropertyValue('line-clamp');
  return clamp !== '' && clamp !== 'none';
}

/** True when *el* has more text than it shows. */
function isTruncated(el: Element): boolean {
  const view = el.ownerDocument.defaultView;
  if (view && clampsLines(view.getComputedStyle(el))) return el.scrollHeight > el.clientHeight;
  return el.scrollWidth > el.clientWidth;
}

/** The element's text as one line, the way the user would read it whole. */
function fullText(el: Element): string {
  return (el.textContent ?? '').replace(/\s+/g, ' ').trim();
}
