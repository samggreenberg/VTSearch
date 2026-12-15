import { ChangeDetectionStrategy, Component, computed, effect, inject, input, output, signal } from '@angular/core';

import { Observable } from 'rxjs';

import { FieldOptions, ImporterField, ImporterInfo, PluginFieldListingResponse } from '../../models/api.models';
import { DatasourceImportersApiService } from '../../services/datasource-importers-api.service';
import { apiErrorMessage } from '../../utils/api-error';
import { FieldOptionsFetcher } from '../../utils/dynamic-field-options';
import { FieldListingFetcher } from '../../utils/plugin-field-listing';
import {
  EMPTY_PLUGIN_FIELDS_STATE,
  PluginFieldsFormComponent,
  PluginFieldsState,
} from '../plugin-fields-form/plugin-fields-form.component';

/** The calls this form makes against whichever plugin family backs it.
 *
 *  Both {@link DatasourceImportersApiService} and
 *  {@link SeedImportersApiService} satisfy this structurally, so switching
 *  families is a matter of binding a different service — the field
 *  rendering, dynamic-option refresh, validation, and error handling are
 *  identical across families because they all come from the same
 *  {@link ImporterField} declarations. */
export interface PluginImportApi {
  run(
    pluginName: string,
    values: Record<string, string>,
    file?: File,
    fileFieldKey?: string,
  ): Observable<unknown>;
  getFieldOptions(
    pluginName: string,
    fieldKey: string,
    values: Record<string, string>,
  ): Observable<{ options: FieldOptions[] }>;
  getFieldListing(
    pluginName: string,
    fieldKey: string,
    path: string,
    values: Readonly<Record<string, unknown>>,
  ): Observable<PluginFieldListingResponse>;
}

/** Dynamic form for one media-fetching plugin, rendered from its declared
 *  plugin fields (the single-item sibling of the Add Dataset modal's
 *  generic importer form).  Submitting runs the plugin server-side; what it
 *  fetched lands in ``example_media/`` and is emitted for the caller to use.
 *
 *  Family-neutral: {@link api} decides which endpoints the form talks to.
 *  It defaults to the datasource importers (fetch a *single* exemplar), and
 *  the New Detector modal's Blank flow rebinds it to the seed importers
 *  (fetch a *batch* of unlabeled seeds).  The emitted payload's shape is
 *  therefore the bound family's, so callers narrow it themselves.
 *
 *  Used by the New Detector modal's example picker and seed tabs, and by
 *  the re-sort prompt modal's swap-the-exemplar picker. */
@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-plugin-import-form',
  standalone: true,
  imports: [PluginFieldsFormComponent],
  templateUrl: './plugin-import-form.component.html',
  styleUrl: './plugin-import-form.component.scss',
})
export class PluginImportFormComponent {
  private datasourceApi = inject(DatasourceImportersApiService);

  /** The plugin whose fields to render. */
  readonly importer = input.required<ImporterInfo>();

  /** Which plugin family's endpoints to call.  Defaults to datasource
   *  importers so the single-exemplar callers need no binding. */
  readonly api = input<PluginImportApi>(this.datasourceApi);

  /** Label of the submit button in its resting state. */
  readonly submitLabel = input('Load');

  /** Tooltip on the submit button. */
  readonly submitTitle = input('Fetch this media item and use it as the example');

  /** Message shown when the run fails without a server-supplied one. */
  readonly errorFallback = input('Failed to fetch the media item');

  /** Emits the bound family's run-response once the plugin run succeeds. */
  readonly imported = output<unknown>();

  /** The plugin's declared fields, as the shared form renders them. A new
   *  array only when the plugin changes, so the form re-seeds only then. */
  readonly fields = computed(() => (this.importer().fields ?? []) as ImporterField[]);

  /** Fetches a ``dynamic_options`` list from the bound family. */
  readonly fetchOptions: FieldOptionsFetcher = (key, values) =>
    this.api().getFieldOptions(this.importer().name, key, values);

  /** Lists a folder of a ``plugin_path`` field's tree from the bound family. */
  readonly fetchListing: FieldListingFetcher = (key, path, values) =>
    this.api().getFieldListing(this.importer().name, key, path, values);

  /** What the fields hold, as the form last reported it. */
  readonly fieldsState = signal<PluginFieldsState>(EMPTY_PLUGIN_FIELDS_STATE);
  readonly submitting = signal(false);
  readonly error = signal('');

  constructor() {
    // A different plugin starts clean. The form re-seeds its own fields and
    // reports them, so only what this component owns is reset here.
    effect(() => {
      this.importer();
      this.submitting.set(false);
      this.error.set('');
    });
  }

  /** The first required field still without a value (``"Path is
   *  required"``), or ``''`` once every one has one: the submit button's
   *  disabled state and its tooltip both read this (#5533). */
  get submitBlocker(): string {
    return this.fieldsState().blocker;
  }

  get canSubmit(): boolean {
    return !this.submitting() && !this.submitBlocker;
  }

  submit(): void {
    if (!this.canSubmit) return;
    this.submitting.set(true);
    this.error.set('');
    const { values, file, fileFieldKey } = this.fieldsState();
    this.api()
      .run(this.importer().name, { ...values }, file ?? undefined, fileFieldKey ?? undefined)
      .subscribe({
        next: (res) => {
          this.submitting.set(false);
          this.imported.emit(res);
        },
        error: (err) => {
          this.submitting.set(false);
          this.error.set(apiErrorMessage(err, this.errorFallback()));
        },
      });
  }
}
