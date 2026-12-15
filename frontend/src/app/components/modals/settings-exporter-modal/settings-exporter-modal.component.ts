import { ChangeDetectionStrategy, Component, computed, inject, OnDestroy, output, signal } from '@angular/core';
import { rxResource } from '@angular/core/rxjs-interop';

import { FormsModule } from '@angular/forms';
import { ModalComponent } from '../../modal/modal.component';
import { IconComponent } from '../../icon/icon.component';
import { FieldHintIconComponent } from '../../field-hint-icon/field-hint-icon.component';
import { SettingsIoApiService } from '../../../services/settings-io-api.service';
import { ImporterField } from '../../../models/api.models';
import { visibleFields } from '../../../utils/plugin-fields';
import type { SettingsExporterEntry } from '../../../generated/api-client/models/settings-exporter-entry';
import type { RunSettingsExportResponse } from '../../../generated/api-client/models/run-settings-export-response';
import { apiErrorMessage } from '../../../utils/api-error';
import { DynamicFieldOptions } from '../../../utils/dynamic-field-options';
import { FieldListingFetcher } from '../../../utils/plugin-field-listing';
import { PluginCheckboxComponent } from '../../plugin-checkbox/plugin-checkbox.component';
import { PluginComboboxComponent } from '../../plugin-combobox/plugin-combobox.component';
import { PluginPathFieldComponent } from '../../plugin-path-field/plugin-path-field.component';

type ModalView = 'picker' | 'form';

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-settings-exporter-modal',
  standalone: true,
  imports: [FormsModule, ModalComponent, IconComponent, FieldHintIconComponent, PluginCheckboxComponent, PluginComboboxComponent, PluginPathFieldComponent],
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
  formValues: Record<string, string> = {};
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
  /** Option lists for the selected exporter's ``dynamic_options`` fields;
   *  the export-side twin of the settings-importer gap fixed in #3802. */
  readonly fieldOptions = new DynamicFieldOptions((key, values) =>
    this.settingsIoApi.getExporterFieldOptions(this.selectedExporter!.name, key, values),
  );
  /** Lists a folder of one of the selected exporter's ``plugin_path`` trees. */
  readonly fetchFieldListing: FieldListingFetcher = (key, path, values) =>
    this.settingsIoApi.getExporterFieldListing(this.selectedExporter!.name, key, path, values);
  private closeTimer: ReturnType<typeof setTimeout> | null = null;

  get modalTitle(): string {
    if (this.view === 'form' && this.selectedExporter) {
      return this.selectedExporter.display_name || this.selectedExporter.name;
    }
    return 'Export Settings';
  }

  /** Typed view of the selected exporter's plugin fields for the template
   *  (the generated SettingsExporterEntry types `fields` as an open dict
   *  because plugin field schemas aren't part of the OpenAPI client), less
   *  any whose ``visible_when`` fails on the current `formValues`. */
  get selectedExporterFields(): ImporterField[] {
    return visibleFields(this.allFields, this.formValues);
  }

  /** Every declared field, the ones the form doesn't render included. */
  private get allFields(): ImporterField[] {
    return (this.selectedExporter?.fields ?? []) as ImporterField[];
  }

  selectExporter(exporter: SettingsExporterEntry): void {
    this.selectedExporter = exporter;
    this.formValues = {};
    this.exportError.set('');
    this.successMessage.set('');
    this.fieldOptions.reset();
    const fields = (exporter.fields ?? []) as ImporterField[];
    for (const field of fields) {
      if (field.default) {
        this.formValues[field.key] = field.default;
      } else if (
        field.field_type === 'select' &&
        !field.dynamic_options &&
        !field.allow_free_text &&
        (field.options?.length ?? 0) > 0
      ) {
        this.formValues[field.key] = field.options![0];
      }
    }
    this.fieldOptions.refreshAll(fields, this.formValues);
    // If the exporter has no fields, submit immediately
    if (fields.length === 0) {
      this.view = 'form';
      this.submit();
    } else {
      this.view = 'form';
    }
  }

  /** Re-fetch the options of every field that depends on the one just
   *  edited, so a ``depends_on`` chain stays consistent. */
  onFormFieldChanged(changedKey: string): void {
    if (!this.selectedExporter?.fields) return;
    // Every field, so one a condition hides now doesn't reappear with a
    // list fetched for the old value.
    this.fieldOptions.refreshDependentsOf(changedKey, this.allFields, this.formValues);
  }

  back(): void {
    this.view = 'picker';
    this.selectedExporter = null;
    this.exportError.set('');
    this.successMessage.set('');
    this.fieldOptions.reset();
  }

  submit(): void {
    if (!this.selectedExporter) return;
    this.submitting.set(true);
    this.exportError.set('');
    this.successMessage.set('');

    this.settingsIoApi.runExport(this.selectedExporter.name, this.formValues).subscribe({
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
