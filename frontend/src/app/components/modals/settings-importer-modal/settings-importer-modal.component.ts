import { ChangeDetectionStrategy, Component, computed, inject, OnDestroy, output, signal } from '@angular/core';
import { rxResource } from '@angular/core/rxjs-interop';

import { ModalComponent } from '../../modal/modal.component';
import { IconComponent } from '../../icon/icon.component';
import { SettingsIoApiService } from '../../../services/settings-io-api.service';
import { ImporterField } from '../../../models/api.models';
import type { SettingsImporterEntry } from '../../../generated/api-client/models/settings-importer-entry';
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
  selector: 'vt-settings-importer-modal',
  standalone: true,
  imports: [ModalComponent, IconComponent, PluginFieldsFormComponent],
  templateUrl: './settings-importer-modal.component.html',
  styleUrl: './settings-importer-modal.component.scss',
})
export class SettingsImporterModalComponent implements OnDestroy {
  readonly closed = output<void>();
  readonly imported = output<void>();

  private readonly settingsIoApi = inject(SettingsIoApiService);

  view: ModalView = 'picker';

  // Eager `rxResource`: loads the settings-importer list once on creation,
  // wrapping the generated-client read so the interceptor chain still applies.
  private readonly importersResource = rxResource({
    stream: () => this.settingsIoApi.listImporters(),
  });
  // Behind `hasValue()`: `value()` throws once the read fails (#5661), which
  // took the "Failed to load" message below down with it.
  readonly importers = computed<SettingsImporterEntry[]>(() =>
    (this.importersResource.hasValue() ? this.importersResource.value() : []).filter((imp) => !imp.hidden_from_picker),
  );
  readonly loading = computed(() => this.importersResource.isLoading());
  /** The list read failed, so an empty list says nothing about what exists. */
  readonly listFailed = computed(() => this.importersResource.error() != null);

  selectedImporter: SettingsImporterEntry | null = null;
  /** The selected importer's declared fields, set once per selection so the
   *  form re-seeds only when the importer changes. */
  selectedImporterFields: ImporterField[] = [];
  /** What the importer's fields hold, as the form last reported it. */
  readonly fieldsState = signal<PluginFieldsState>(EMPTY_PLUGIN_FIELDS_STATE);
  // Signalized: the submit subscribe writes these from an unpatched callback.
  readonly submitting = signal(false);

  /** Error from a failed import action; the list-load failure is merged in. */
  private readonly importError = signal('');
  readonly error = computed(
    () =>
      this.importError() ||
      (this.importersResource.error() ? 'Failed to load settings importers' : ''),
  );
  readonly successMessage = signal('');
  /** Fetches one of the selected importer's ``dynamic_options`` lists, so a
   *  settings importer that computes its options at runtime gets them and
   *  its ``get_field_options()`` is called (#3802). */
  readonly fetchFieldOptions: FieldOptionsFetcher = (key, values) =>
    this.settingsIoApi.getImporterFieldOptions(this.selectedImporter!.name, key, values);
  readonly fetchFieldListing: FieldListingFetcher = (key, path, values) =>
    this.settingsIoApi.getImporterFieldListing(this.selectedImporter!.name, key, path, values);
  private closeTimer: ReturnType<typeof setTimeout> | null = null;

  get modalTitle(): string {
    if (this.view === 'form' && this.selectedImporter) {
      return this.selectedImporter.display_name || this.selectedImporter.name;
    }
    return 'Import Settings';
  }

  selectImporter(importer: SettingsImporterEntry): void {
    this.selectedImporter = importer;
    // The generated SettingsImporterEntry types `fields` as an open dict,
    // since plugin field schemas aren't part of the OpenAPI client.
    this.selectedImporterFields = (importer.fields ?? []) as ImporterField[];
    // What the form will report once it renders, so Import is never live for
    // an instant with a required field empty.
    this.fieldsState.set(seededFieldsState(this.selectedImporterFields));
    this.importError.set('');
    this.successMessage.set('');
    this.view = 'form';
  }

  back(): void {
    this.view = 'picker';
    this.selectedImporter = null;
    this.selectedImporterFields = [];
    this.fieldsState.set(EMPTY_PLUGIN_FIELDS_STATE);
    this.importError.set('');
    this.successMessage.set('');
  }

  /** The step still owed before Import can run (a required field without a
   *  value), or ``''`` once it can. The button's disabled state and its
   *  tooltip both read this (#5533). */
  get submitBlocker(): string {
    return this.fieldsState().blocker;
  }

  get canSubmit(): boolean {
    return !!this.selectedImporter && !this.submitting() && !this.submitBlocker;
  }

  submit(): void {
    // Enter in a field reaches here past the disabled Import button.
    if (!this.selectedImporter || !this.canSubmit) return;
    this.submitting.set(true);
    this.importError.set('');
    this.successMessage.set('');

    const { values, file, fileFieldKey } = this.fieldsState();
    this.settingsIoApi
      .runImport(this.selectedImporter.name, values, file ?? undefined, fileFieldKey ?? undefined)
      .subscribe({
        next: (res) => {
          this.submitting.set(false);
          this.successMessage.set(res.message || 'Settings imported successfully');
          this.imported.emit();
          this.closeTimer = setTimeout(() => this.close(), 1500);
        },
        error: (err) => {
          this.submitting.set(false);
          this.importError.set(apiErrorMessage(err, 'Import failed'));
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
