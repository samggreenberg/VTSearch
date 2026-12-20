import { ChangeDetectionStrategy, Component, DestroyRef, effect, inject, input, OnInit, output, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';

import { FieldHintIconComponent } from '../../../field-hint-icon/field-hint-icon.component';
import { IconComponent } from '../../../icon/icon.component';
import { ImporterField } from '../../../../models/api.models';
import { ExportersApiService } from '../../../../services/exporters-api.service';
import { FieldOptionsFetcher } from '../../../../utils/dynamic-field-options';
import type { FieldListingFetcher } from '../../../../utils/plugin-field-listing';
import type { ExporterEntry } from '../../../../generated/api-client/models/exporter-entry';
import {
  PluginFieldsFormComponent,
  PluginFieldsState,
  seededFieldValues,
} from '../../../plugin-fields-form/plugin-fields-form.component';

/** The fields of the "None" tab, or of an exporter that declares none: one
 *  array, so the form is not handed a fresh one on every check. */
const NO_FIELDS: readonly ImporterField[] = Object.freeze([]);

/** Whether *a* and *b* hold the same keys with the same values. */
function sameValues(a: Readonly<Record<string, unknown>>, b: Readonly<Record<string, unknown>>): boolean {
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every((k) => Object.is(a[k], b[k]));
}

/** The selected exporter + its per-exporter field-value map, emitted to the
 *  parent so it can persist both onto the settings object. */
export interface AutoFindExporterChange {
  exporter: string;
  fieldValues: Record<string, Record<string, string>>;
}

/**
 * Settings tab body for "AutoFind".
 *
 * Configures the **Results Exporter** - a tab strip with one tab per pickable
 * exporter (plus "None"). The active tab is the exporter that runs
 * automatically after an AutoFind; its tab body renders that exporter's own
 * fields, through the shared `vt-plugin-fields-form`. Field values are kept
 * per-exporter so switching tabs keeps each exporter's config. Edits are
 * emitted to the parent, which saves them as `autofind_exporter` /
 * `autofind_exporter_field_values`.
 *
 * *Which* detectors auto-run is not chosen here: that's the Dashboard's
 * Drafts/AutoFind detector tabs (each detector's ⋯ menu moves it between
 * them, driving `PUT /api/detectors/registry/<id>/autofind` and the caller's
 * per-user `autofind_detectors` list).
 */
@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-auto-find-settings',
  standalone: true,
  imports: [FieldHintIconComponent, IconComponent, PluginFieldsFormComponent],
  templateUrl: './auto-find-settings.component.html',
})
export class AutoFindSettingsComponent implements OnInit {
  private exportersApi = inject(ExportersApiService);

  constructor() {
    // Seed the active tab + working field-values from the inputs, and re-seed
    // whenever the parent pushes new values. Replaces the old `ngOnInit`
    // seeding + `ngOnChanges` (signal inputs don't fire `ngOnChanges`). As a
    // component effect this runs before the first template check, so the
    // initial tab/values are set with no flash.
    effect(() => {
      this.activeExporter = this.autofindExporter() || '';
      this.fieldValues = this.cloneFieldValues(this.autofindExporterFieldValues());
      // Reads `loadingExporters`, so this also re-runs when the exporter list
      // lands - the first moment the restored exporter's fields are known.
      this.adoptActiveExporter();
    });
  }

  /** Currently configured results-exporter name ('' = no auto-export). */
  readonly autofindExporter = input('');
  /** Per-exporter saved field values: `{exporter_name: {field_key: value}}`. */
  readonly autofindExporterFieldValues = input<Record<string, Record<string, string>>>({});

  /** Emits the new exporter selection + field-value map for the parent to
   *  persist whenever the user changes the exporter or any of its fields. */
  readonly exporterChange = output<AutoFindExporterChange>();

  // Written from the async load subscribe below (not a zoneless CD trigger)
  // yet read in the template, so they must be signals to repaint on emit;
  // plain-property writes inside a subscribe callback never schedule change
  // detection under zoneless, which is what left "Loading…" stuck forever.
  readonly exporters = signal<ExporterEntry[]>([]);
  readonly loadingExporters = signal(true);

  /** Active exporter tab ('' = the "None" tab). Mirrors ``autofindExporter``
   *  but is the single source of truth for which tab body is shown. */
  activeExporter = '';
  /** Working copy of the per-exporter field values (cloned from the input so
   *  edits don't mutate the parent's object before it persists them). */
  fieldValues: Record<string, Record<string, string>> = {};

  /** The active exporter's declared fields, ``hidden`` ones included: what
   *  its form renders from. Set when the exporter is adopted, so the form
   *  re-seeds only when the exporter changes. */
  activeFields: readonly ImporterField[] = NO_FIELDS;
  /** What the active exporter's form starts from: its saved values with
   *  their blanks filled from the declared defaults. */
  activeInitialValues: Record<string, string> = {};

  /** Fetches one of the active exporter's ``dynamic_options`` lists, so an
   *  exporter that computes its destinations at runtime gets a filled
   *  dropdown here (issue #3360). */
  readonly fetchFieldOptions: FieldOptionsFetcher = (key, values) =>
    this.exportersApi.getFieldOptions(this.activeExporter, key, values);
  readonly fetchFieldListing: FieldListingFetcher = (key, path, values) =>
    this.exportersApi.getFieldListing(this.activeExporter, key, path, values);

  private readonly destroyRef = inject(DestroyRef);

  ngOnInit(): void {
    this.exportersApi
      .getExporters()
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (list) => {
          // AutoFind runs its export on a scored run, so only exporters that
        // implement that payload belong in this picker.
        this.exporters.set(
          (list || []).filter(
            (exp) => !exp.hidden_from_picker && (exp.supported_payloads ?? []).includes('find_results'),
          ),
        );
          this.loadingExporters.set(false);
        },
        error: () => {
          this.loadingExporters.set(false);
        },
      });
  }

  // --- Results Exporter ----------------------------------------------------

  /** Select an exporter tab. ``''`` is the "None" tab (auto-export off).
   *  Seeding the newly-active exporter's declared defaults is
   *  :meth:`adoptActiveExporter`'s job, so it happens here and on a restored
   *  selection alike. Emits the change for persistence. */
  selectExporter(name: string): void {
    this.activeExporter = name;
    // Seeding emits on its own; emitting again here would PUT the settings
    // twice for one click.
    if (!this.adoptActiveExporter()) this.emitChange();
  }

  /** Current value for a field of the active exporter. */
  fieldValue(key: string): string {
    return this.fieldValues[this.activeExporter]?.[key] ?? '';
  }

  /** The form's report: persist any change to the active exporter's values,
   *  a typed one or an option list's auto-selection alike.
   *
   *  *formFields* is the field list the reporting form holds. One that is not
   *  {@link activeFields} has not yet taken the exporter just picked (an
   *  option list for the tab just left, landing before the form re-seeds), so
   *  its values belong to that other exporter and are not saved under this
   *  one. A report equal to what is saved changes nothing, which is what
   *  keeps the form's own seeding from PUTting the settings back unchanged. */
  onFieldsState(state: PluginFieldsState, formFields: readonly ImporterField[]): void {
    if (!this.activeExporter || formFields !== this.activeFields) return;
    if (sameValues(this.fieldValues[this.activeExporter] ?? {}, state.values)) return;
    this.fieldValues = { ...this.fieldValues, [this.activeExporter]: { ...state.values } };
    this.emitChange();
  }

  /** Exporter whose fields the form was last given. ``null`` until the
   *  exporter list has loaded, because the fields aren't known before then. */
  private adoptedFor: string | null = null;

  /** Adopt the active exporter: hand its fields to the form, and fill its
   *  blank values from their declared defaults (the first option, for a
   *  strict select with none), as the form will seed them. Once per
   *  exporter. Returns whether it emitted a change (so a caller that would
   *  emit anyway doesn't emit twice).
   *
   *  The seeding runs on *every* arrival at an exporter tab, not just the
   *  first pick: a selection restored from saved settings never passes
   *  through :meth:`selectExporter`, so seeding there alone left a configured
   *  exporter's defaults invisible - and a field that *gained* a default
   *  after the exporter was first configured stayed blank forever (issue
   *  #3874). A stored empty string counts as blank, matching the backend's
   *  ``normalize_field_values``.
   *
   *  The guard is what keeps this safe to call from the seeding effect: the
   *  parent re-pushes both inputs on every emit, so an unguarded seed here
   *  would answer its own save forever. */
  private adoptActiveExporter(): boolean {
    if (this.loadingExporters()) return false;
    if (this.adoptedFor === this.activeExporter) return false;
    this.adoptedFor = this.activeExporter;

    const exporter = this.exporters().find((e) => e.name === this.activeExporter);
    this.activeFields = (exporter?.fields as ImporterField[] | undefined) ?? NO_FIELDS;
    // No tab for it (the None tab, or an exporter no longer offered): leave
    // whatever is saved for it alone.
    if (!exporter) {
      this.activeInitialValues = {};
      return false;
    }
    const saved = this.fieldValues[this.activeExporter] ?? {};
    const seeded = seededFieldValues(this.activeFields, saved);
    this.activeInitialValues = seeded;
    // Commit only when seeding changed something, so merely opening this tab
    // doesn't PUT the settings back unchanged.
    if (sameValues(saved, seeded)) return false;
    this.fieldValues = { ...this.fieldValues, [this.activeExporter]: seeded };
    this.emitChange();
    return true;
  }

  private cloneFieldValues(
    src: Record<string, Record<string, string>>,
  ): Record<string, Record<string, string>> {
    const out: Record<string, Record<string, string>> = {};
    for (const [name, vals] of Object.entries(src || {})) {
      out[name] = { ...vals };
    }
    return out;
  }

  private emitChange(): void {
    this.exporterChange.emit({
      exporter: this.activeExporter,
      fieldValues: this.cloneFieldValues(this.fieldValues),
    });
  }
}
