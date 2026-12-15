import {
  ChangeDetectionStrategy,
  Component,
  computed,
  DestroyRef,
  effect,
  inject,
  input,
  output,
  signal,
  untracked,
} from '@angular/core';

import { FormsModule } from '@angular/forms';
import { of } from 'rxjs';

import { ImporterField } from '../../models/api.models';
import { DynamicFieldOptions, FieldOptionsFetcher } from '../../utils/dynamic-field-options';
import { FieldListingFetcher } from '../../utils/plugin-field-listing';
import { visibleFields } from '../../utils/plugin-fields';
import { FieldHintIconComponent } from '../field-hint-icon/field-hint-icon.component';
import { FileBrowserComponent } from '../file-browser/file-browser.component';
import { PluginCheckboxComponent } from '../plugin-checkbox/plugin-checkbox.component';
import { PluginComboboxComponent } from '../plugin-combobox/plugin-combobox.component';
import { PluginPathFieldComponent } from '../plugin-path-field/plugin-path-field.component';

/** What a plugin-fields form holds, as {@link PluginFieldsFormComponent}
 *  reports it on every change. */
export interface PluginFieldsState {
  /** Every declared field's value, hidden and switched-off fields included:
   *  what the plugin run is sent. */
  values: Record<string, string>;
  /** The file a ``file`` field picked, sent beside ``values`` as multipart. */
  file: File | null;
  /** The key of the field ``file`` belongs to. */
  fileFieldKey: string | null;
  /** The first rendered required field still without a value (``"Path is
   *  required"``), or ``''`` once every one has one. A host's submit button
   *  reads it for both its disabled state and its tooltip (#5533). */
  blocker: string;
}

/** The fields whose option lists the form fetches: every one the user could
 *  ever reach, whatever the current values make of each ``visible_when``, so
 *  a field a condition brings back arrives with a current list. A ``hidden``
 *  field is left out: its value is the one its author fixed, which neither a
 *  fetched list nor a ``depends_on`` blanking may replace. */
function reachableFields(fields: readonly ImporterField[]): ImporterField[] {
  return visibleFields(fields);
}

/** Whether a change to *key* touches *field*: a ``dynamic_options`` field
 *  re-fetches its list, and a ``plugin_path`` field is blanked, since its
 *  pick named something in a tree that may have changed. */
function dependsOn(field: ImporterField, key: string): boolean {
  const refreshes = !!field.dynamic_options || field.field_type === 'plugin_path';
  return refreshes && (field.depends_on ?? []).includes(key);
}

/** Field types rendered as a one-line ``<input>`` of that same type. */
const TEXT_INPUT_TYPES: ReadonlySet<string> = new Set(['password', 'email', 'url']);

/** What a ``server_path`` field names. ``'open'``: a file that already
 *  exists, so its box carries the file browser's Browse button (an importer's
 *  path). ``'save'``: somewhere to write, which may not exist yet, so a plain
 *  path box (an exporter's ``Save to`` path, a sync target's folder). The
 *  field declaration does not say which; the plugin family does, so the host
 *  sets it. */
export type ServerPathMode = 'open' | 'save';

/** See {@link PluginFieldsFormComponent.layout}. */
export type PluginFieldsLayout = 'stack' | 'row';

/** The state of a form with nothing in it: what a host holds before the form
 *  first reports. */
export const EMPTY_PLUGIN_FIELDS_STATE: PluginFieldsState = Object.freeze({
  values: {},
  file: null,
  fileFieldKey: null,
  blocker: '',
});

/** The values a freshly shown form starts from: the host's *initial* value
 *  for a field where it has one, else the field's declared ``default``, else
 *  the first option of a strict static select (a select offers no blank row,
 *  so the value must be one it shows). A dynamic or free-text select starts
 *  blank: its options are not known yet, or a blank is a legal answer.
 *
 *  A blank *initial* value counts as none, as the server's
 *  ``normalize_field_values`` reads a blank: a field declaring a default has
 *  no way to say "deliberately empty" (#3874). Keys naming no declared field
 *  are dropped. */
export function seededFieldValues(
  fields: readonly ImporterField[],
  initial?: Readonly<Record<string, unknown>> | null,
): Record<string, string> {
  const values: Record<string, string> = {};
  for (const field of fields) {
    const given = initial?.[field.key];
    if (given !== undefined && given !== null && String(given).trim() !== '') {
      values[field.key] = String(given);
    } else if (field.default) {
      values[field.key] = field.default;
    } else if (
      field.field_type === 'select' &&
      !field.dynamic_options &&
      !field.allow_free_text &&
      (field.options?.length ?? 0) > 0
    ) {
      values[field.key] = field.options![0];
    }
  }
  return values;
}

/** The first field a submit still needs (``"Path is required"``), or ``''``.
 *  Only rendered fields count: a ``hidden`` one carries its fixed default,
 *  and one whose ``visible_when`` fails is not required while it is off. */
export function requiredFieldBlocker(
  fields: readonly ImporterField[],
  values: Readonly<Record<string, unknown>>,
  file: File | null,
): string {
  for (const field of visibleFields(fields, values)) {
    if (!field.required) continue;
    // A number input's model is a number (or null once cleared), so test the
    // string form rather than calling `.trim()` on whatever is there.
    const raw = values[field.key];
    const missing = field.field_type === 'file' ? !file : raw === undefined || raw === null || String(raw).trim() === '';
    if (missing) return `${field.label || field.key} is required`;
  }
  return '';
}

/** The state a form for *fields* reports on seeding, for a host that needs
 *  it the moment it picks a plugin rather than once the form has rendered.
 *  Pass the *initial* values the host binds, if any. */
export function seededFieldsState(
  fields: readonly ImporterField[],
  initial?: Readonly<Record<string, unknown>> | null,
): PluginFieldsState {
  const values = seededFieldValues(fields, initial);
  return { values, file: null, fileFieldKey: null, blocker: requiredFieldBlocker(fields, values, null) };
}

/** The form a plugin's declared fields render as, shared by every surface
 *  that runs or configures a plugin from its fields: the Import Labels modal,
 *  the New Detector modal's Trained tab and auto-export section,
 *  `vt-plugin-import-form` (the New Detector example and seed tabs, the
 *  re-sort prompt's exemplar swap), the Export dialog, the settings import
 *  and export modals, the AutoFind results dialog, the Settings AutoFind tab
 *  and the Dashboard's Auto-export dialog. The forms that still render their
 *  own are listed, with why, in `utils/plugin-fields.ts`.
 *
 *  It owns everything the fields themselves need: seeding defaults, fetching
 *  ``dynamic_options`` lists and re-fetching them down a ``depends_on``
 *  chain, browsing a ``plugin_path`` field's plugin-served tree,
 *  ``visible_when`` and ``hidden``, the free-text combobox versus the strict
 *  select, and capturing a ``file`` field's upload. A new field type
 *  lands here once. The host owns the rest: which plugin, where the submit
 *  button sits, and what a run does.
 *
 *  It reports through {@link stateChange} once on seeding and again on every
 *  change, an option list auto-selecting a value included, so the host's
 *  copy is always the form's. A new {@link fields} array re-seeds the form;
 *  bind one whose identity changes only with the plugin. A host with values
 *  of its own (saved settings, a default it resolved) binds
 *  {@link initialValues}, and one whose value changes after seeding writes it
 *  with {@link patchValues}. */
@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-plugin-fields-form',
  standalone: true,
  imports: [
    FormsModule,
    FieldHintIconComponent,
    FileBrowserComponent,
    PluginCheckboxComponent,
    PluginComboboxComponent,
    PluginPathFieldComponent,
  ],
  templateUrl: './plugin-fields-form.component.html',
  styleUrl: './plugin-fields-form.component.scss',
  host: { '[class.row-layout]': "layout() === 'row'" },
})
export class PluginFieldsFormComponent {
  /** Every field the plugin declares, the ones the form does not render
   *  included: a ``hidden`` field is still seeded and submitted. */
  readonly fields = input.required<readonly ImporterField[]>();

  /** Fetches the option list of one ``dynamic_options`` field, from
   *  whichever plugin family backs the form. ``null`` for a family with no
   *  field-options endpoint (labelset sources): a ``dynamic_options`` field
   *  then offers the static ``options`` it was declared with. */
  readonly fetchOptions = input.required<FieldOptionsFetcher | null>();

  /** The values to start from in place of the declared defaults: the saved
   *  settings being edited, or a default the host resolved (a
   *  ``{detector_name}`` template, a generated filename). Read when the form
   *  seeds, so it takes effect with a new {@link fields} array and never
   *  overwrites what the user has typed since. A key it leaves out, or
   *  holds blank, starts from the field's own default. */
  readonly initialValues = input<Readonly<Record<string, unknown>> | null>(null);

  /** What the form's ``server_path`` fields name; see {@link ServerPathMode}. */
  readonly serverPathMode = input<ServerPathMode>('open');

  /** Lists one folder of a ``plugin_path`` field's tree, from the same
   *  plugin family. ``null`` for a family with no field-listing endpoint
   *  (labelset sources): a ``plugin_path`` field then renders as a plain
   *  path box. */
  readonly fetchListing = input.required<FieldListingFetcher | null>();

  /** Prefix for each control's DOM id (``<prefix><field key>``), so two
   *  forms on one page cannot collide and a `<label for>` finds its control. */
  readonly idPrefix = input('pff-');

  /** Shown in place of the fields when none renders; nothing when blank. */
  readonly emptyText = input('');

  /** How the fields sit in the host's container. ``stack`` (the default)
   *  leaves each field's ``.form-group`` to a column container; ``row`` makes
   *  them items of a wrapping flex row that share its width, as a tabbed
   *  exporter pane lays its fields out beside the action button. The rule
   *  lives here because a host's own styles cannot reach this template. */
  readonly layout = input<PluginFieldsLayout>('stack');

  /** The form's state, once on seeding and after every change. */
  readonly stateChange = output<PluginFieldsState>();

  /** Enter in a one-line field. The host decides whether a submit is
   *  possible, as it does for its own button. */
  readonly submitRequested = output<void>();

  /** The values as the template reads them: a copy of
   *  {@link workingValues}, re-published after every write to it. */
  readonly values = signal<Record<string, string>>({});

  /** The same values as one stable, mutable object: what
   *  {@link DynamicFieldOptions} reads its ``depends_on`` snapshot from, and
   *  writes a blanked or auto-selected value into once a request returns. */
  private workingValues: Record<string, string> = {};
  private file: File | null = null;
  private fileFieldKey: string | null = null;

  /** Option lists for the ``dynamic_options`` fields. A value an option list
   *  auto-selects is a change like any other, so it is published too. */
  readonly fieldOptions = new DynamicFieldOptions(
    (key, values) => {
      const fetch = this.fetchOptions();
      if (fetch) return fetch(key, values);
      const declared = this.fields().find((f) => f.key === key)?.options ?? [];
      return of({ options: declared.map((o) => ({ value: o, label: o })) });
    },
    () => this.publish(),
  );

  /** The fields the form renders: not ``hidden``, and not switched off by a
   *  failing ``visible_when``. */
  readonly renderedFields = computed(() => visibleFields(this.fields(), this.values()));

  constructor() {
    effect(() => {
      const fields = this.fields();
      // Untracked: seeding reads the fetcher and writes `values`, and neither
      // may re-seed the form.
      untracked(() => this.seed(fields));
    });
    // A list that lands after the form is gone has nobody to tell.
    inject(DestroyRef).onDestroy(() => this.fieldOptions.reset());
  }

  private seed(fields: readonly ImporterField[]): void {
    this.fieldOptions.reset();
    this.workingValues = seededFieldValues(fields, this.initialValues());
    this.file = null;
    this.fileFieldKey = null;
    this.fieldOptions.refreshAll(reachableFields(fields), this.workingValues);
    this.publish();
  }

  /** Set one field's value: the write every widget makes as it is edited. */
  setValue(key: string, value: string): void {
    this.workingValues[key] = value;
    this.publish();
  }

  /** Write *values* from outside the form, as if each had been entered:
   *  every field that ``depends_on`` one of them re-fetches its options, and
   *  the change is reported once. For a value the host works out after the
   *  form seeded (a name that loaded late, a filename that follows another
   *  control); the host decides whether the user's own value may be
   *  replaced. Keys naming no declared field are ignored. */
  patchValues(values: Readonly<Record<string, string>>): void {
    const fields = this.fields();
    const keys = Object.keys(values).filter((k) => fields.some((f) => f.key === k));
    if (keys.length === 0) return;
    for (const key of keys) this.workingValues[key] = values[key];
    const reachable = reachableFields(fields);
    for (const key of keys) {
      if (reachable.some((f) => dependsOn(f, key))) {
        this.fieldOptions.refreshDependentsOf(key, reachable, this.workingValues);
      }
    }
    this.publish();
  }

  /** A field's value was committed (picked, ticked, chosen, or typed and
   *  left): re-fetch the option list of every field that ``depends_on`` it,
   *  blanking each dependent's stale value first (a ``plugin_path``
   *  dependent is only blanked: its browser lists afresh when next opened).
   *  Every reachable field is considered, so one a condition hides now cannot
   *  come back later with a list fetched for the old value. */
  onFieldChanged(key: string): void {
    const fields = reachableFields(this.fields());
    if (!fields.some((f) => dependsOn(f, key))) return;
    this.fieldOptions.refreshDependentsOf(key, fields, this.workingValues);
    this.publish();
  }

  onFileSelected(event: Event, key: string): void {
    const picked = (event.target as HTMLInputElement).files?.[0];
    if (!picked) return;
    this.file = picked;
    this.fileFieldKey = key;
    this.setValue(key, picked.name);
    this.onFieldChanged(key);
  }

  /** The browser input type of a one-line field: its own for the types the
   *  browser knows, ``text`` for anything else. */
  textInputType(field: ImporterField): string {
    return TEXT_INPUT_TYPES.has(field.field_type) ? field.field_type : 'text';
  }

  onEnter(event: Event): void {
    // No implicit form submission behind the host's back.
    event.preventDefault();
    this.submitRequested.emit();
  }

  private publish(): void {
    const values = { ...this.workingValues };
    this.values.set(values);
    this.stateChange.emit({
      values: { ...values },
      file: this.file,
      fileFieldKey: this.fileFieldKey,
      blocker: requiredFieldBlocker(this.fields(), values, this.file),
    });
  }
}
