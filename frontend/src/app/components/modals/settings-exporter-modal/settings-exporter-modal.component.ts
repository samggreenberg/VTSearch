import { ChangeDetectionStrategy, Component, computed, inject, OnDestroy, output, signal } from '@angular/core';
import { rxResource } from '@angular/core/rxjs-interop';

import { ModalComponent } from '../../modal/modal.component';
import { IconComponent } from '../../icon/icon.component';
import { SettingsIoApiService } from '../../../services/settings-io-api.service';
import { ImporterField } from '../../../models/api.models';
import { visibleFields } from '../../../utils/plugin-fields';
import type { SettingsExporterEntry } from '../../../generated/api-client/models/settings-exporter-entry';
import type { RunSettingsExportResponse } from '../../../generated/api-client/models/run-settings-export-response';
import { apiErrorMessage } from '../../../utils/api-error';
import { FieldOptionsFetcher } from '../../../utils/dynamic-field-options';
import type { FieldListingFetcher } from '../../../utils/plugin-field-listing';
import {
  EMPTY_PLUGIN_FIELDS_STATE,
  PluginFieldsFormComponent,
  PluginFieldsState,
  seededFieldsState,
} from '../../plugin-fields-form/plugin-fields-form.component';

type ModalView = 'picker' | 'form';

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-settings-exporter-modal',
  standalone: true,
  imports: [ModalComponent, IconComponent, PluginFieldsFormComponent],
  templateUrl: './settings-exporter-modal.component.html',
  styleUrl: './settings-exporter-modal.component.scss',
})
export class SettingsExporterModalComponent implements OnDestroy {
  readonly closed = output<void>();
  readonly exported = output<void>();

  private readonly settingsIoApi = inject(SettingsIoApiService);

  view: ModalView = 'picker';

  // Eager `rxResource`: loads the settings-exporter list once on creation,
  // wrapping the generated-client read so the interceptor chain still applies.
  private readonly exportersResource = rxResource({
    stream: () => this.settingsIoApi.listExporters(),
  });
  // Behind `hasValue()`: `value()` throws once the read fails (#5661), which
  // took the "Failed to load" message below down with it.
  readonly exporters = computed<SettingsExporterEntry[]>(() =>
    (this.exportersResource.hasValue() ? this.exportersResource.value() : []).filter((exp) => !exp.hidden_from_picker),
  );
  readonly loading = computed(() => this.exportersResource.isLoading());
  /** The list read failed, so an empty list says nothing about what exists. */
  readonly listFailed = computed(() => this.exportersResource.error() != null);

  selectedExporter: SettingsExporterEntry | null = null;
  /** The selected exporter's declared fields, set once per selection so the
   *  form re-seeds only when the exporter changes. */
  selectedExporterFields: ImporterField[] = [];
  /** What the exporter's fields hold, as the form last reported it. */
  readonly fieldsState = signal<PluginFieldsState>(EMPTY_PLUGIN_FIELDS_STATE);
  // Signalized: the submit subscribe writes these from an unpatched callback.
  readonly submitting = signal(false);

  /** Error from a failed export action; the list-load failure is merged in. */
  private readonly exportError = signal('');
  readonly error = computed(
    () =>
      this.exportError() ||
      (this.exportersResource.error() ? 'Failed to load settings exporters' : ''),
  );
  readonly successMessage = signal('');
  /** Fetches one of the selected exporter's ``dynamic_options`` lists; the
   *  export-side twin of the settings-importer gap fixed in #3802. */
  readonly fetchFieldOptions: FieldOptionsFetcher = (key, values) =>
    this.settingsIoApi.getExporterFieldOptions(this.selectedExporter!.name, key, values);
  readonly fetchFieldListing: FieldListingFetcher = (key, path, values) =>
    this.settingsIoApi.getExporterFieldListing(this.selectedExporter!.name, key, path, values);
  private closeTimer: ReturnType<typeof setTimeout> | null = null;

  get modalTitle(): string {
    if (this.view === 'form' && this.selectedExporter) {
      return this.selectedExporter.display_name || this.selectedExporter.name;
    }
    return 'Export Settings';
  }

  selectExporter(exporter: SettingsExporterEntry): void {
    this.selectedExporter = exporter;
    // The generated SettingsExporterEntry types `fields` as an open dict,
    // since plugin field schemas aren't part of the OpenAPI client.
    this.selectedExporterFields = (exporter.fields ?? []) as ImporterField[];
    // What the form will report once it renders: what an exporter with
    // nothing to ask runs on, and what keeps Export from being live for an
    // instant with a required field empty.
    const seeded = seededFieldsState(this.selectedExporterFields);
    this.fieldsState.set(seeded);
    this.exportError.set('');
    this.successMessage.set('');
    this.view = 'form';
    // Nothing to ask the user (no fields, or only ``hidden`` ones whose values
    // the author fixed): export straight away.
    if (visibleFields(this.selectedExporterFields, seeded.values).length === 0) this.submit();
  }

  back(): void {
    this.view = 'picker';
    this.selectedExporter = null;
    this.selectedExporterFields = [];
    this.fieldsState.set(EMPTY_PLUGIN_FIELDS_STATE);
    this.exportError.set('');
    this.successMessage.set('');
  }

  /** The step still owed before Export can run (a required field without a
   *  value), or ``''`` once it can. The button's disabled state and its
   *  tooltip both read this (#5533). */
  get submitBlocker(): string {
    return this.fieldsState().blocker;
  }

  get canSubmit(): boolean {
    return !!this.selectedExporter && !this.submitting() && !this.submitBlocker;
  }

  submit(): void {
    // Enter in a field reaches here past the disabled Export button.
    if (!this.selectedExporter || !this.canSubmit) return;
    this.submitting.set(true);
    this.exportError.set('');
    this.successMessage.set('');

    this.settingsIoApi.runExport(this.selectedExporter.name, { ...this.fieldsState().values }).subscribe({
      next: (res: RunSettingsExportResponse) => {
        this.submitting.set(false);

        // Handle browser download response
        if (res.download && res.data) {
          const blob = new Blob([JSON.stringify(res.data, null, 2)], { type: 'application/json' });
          const url = URL.createObjectURL(blob);
          const a = document.createElement('a');
          a.href = url;
          a.download = res.filename || 'settings.json';
          a.click();
          URL.revokeObjectURL(url);
        }

        this.successMessage.set(res.message || 'Settings exported successfully');
        this.exported.emit();
        this.closeTimer = setTimeout(() => this.close(), 1500);
      },
      error: (err) => {
        this.submitting.set(false);
        this.exportError.set(apiErrorMessage(err, 'Export failed'));
      },
    });
  }

  close(): void {
    if (this.closeTimer !== null) {
      clearTimeout(this.closeTimer);
      this.closeTimer = null;
    }
    this.closed.emit();
  }

  ngOnDestroy(): void {
    if (this.closeTimer !== null) {
      clearTimeout(this.closeTimer);
      this.closeTimer = null;
    }
  }
}
