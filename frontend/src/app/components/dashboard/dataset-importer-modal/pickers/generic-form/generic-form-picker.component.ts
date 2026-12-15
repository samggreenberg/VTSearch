import { ChangeDetectionStrategy, Component, computed, inject, signal, input, output, viewChild } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { EMPTY, Subject, catchError, debounceTime, filter, switchMap } from 'rxjs';

import { FormsModule } from '@angular/forms';
import { ClipperChooserComponent, ClipperSelection } from '../../../clipper-chooser/clipper-chooser.component';
import { ImportAdvancedComponent } from '../../import-advanced/import-advanced.component';
import { ImportConfigComponent } from '../../import-config/import-config.component';
import { FieldHintIconComponent } from '../../../../field-hint-icon/field-hint-icon.component';
import { FileBrowserComponent } from '../../../../file-browser/file-browser.component';
import { DatasetsCrudApiService } from '../../../../../services/datasets-crud-api.service';
import { DatasetsListingsApiService } from '../../../../../services/datasets-listings-api.service';
import { apiErrorMessage } from '../../../../../utils/api-error';
import { DynamicFieldOptions } from '../../../../../utils/dynamic-field-options';
import { FieldListingFetcher } from '../../../../../utils/plugin-field-listing';
import { inactiveFieldKeys, visibleFields } from '../../../../../utils/plugin-fields';
import {
  CleanerInfo,
  CleanerSelection,
  ClipperInfo,
  ClipperParameter,
  ConverterInfo,
  EmbedderInfo,
  ImporterField,
  ImporterInfo,
  MediaTypeInfo,
  SourceSpec,
} from '../../../../../models/api.models';
import { ImportDefaultsService } from '../shared/import-defaults.service';
import {
  availableConvertersFor,
  composeEmbedders,
  mediaTypeLabels,
  mediaTypeOptionIcons,
  mediaTypeOptionLabels,
  singleDatasetMediaTypes,
  toFolderName,
  toTypeId,
} from '../shared/media-type.util';
import { OutputDraft, buildOutputDrafts, checkedKindsSummary, convertersByTypeOf, isMultiOutputImporter, outputsFromDrafts, tickCategory } from '../shared/multi-output.util';
import { MultiOutputConfigComponent } from '../../multi-output-config/multi-output-config.component';
import { PluginCheckboxComponent } from '../../../../plugin-checkbox/plugin-checkbox.component';
import { PluginComboboxComponent } from '../../../../plugin-combobox/plugin-combobox.component';
import { PluginPathFieldComponent } from '../../../../plugin-path-field/plugin-path-field.component';

/** How long the form settles before asking the importer to name the dataset.
 *  ``default_display_name`` may resolve a label from a remote service, so
 *  keystrokes must not each cost a round trip. */
const SUGGESTED_NAME_DEBOUNCE_MS = 250;

/** Generic importer form: renders whatever fields an importer declares
 *  (``server_files``, ``pickle``, or any extension importer whose
 *  ``picker_view`` is the catch-all ``"form"``).  Handles dynamic
 *  (server-fetched) select options, the shared embedder/clipper/source-
 *  specs Advanced block, and submission via ``runImporter`` /
 *  ``loadFile``.
 *
 *  One of the four self-contained "picker view" components extracted
 *  from ``DatasetImporterModalComponent``; see that component for the
 *  shared chrome (importer category tabs) all four sit behind. */
@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-generic-form-picker',
  standalone: true,
  imports: [FormsModule, ImportAdvancedComponent, ImportConfigComponent, MultiOutputConfigComponent, ClipperChooserComponent, FieldHintIconComponent, FileBrowserComponent, PluginCheckboxComponent, PluginComboboxComponent, PluginPathFieldComponent],
  templateUrl: './generic-form-picker.component.html',
  styleUrl: './generic-form-picker.component.scss',
})
export class GenericFormPickerComponent {
  private datasetsCrudApi = inject(DatasetsCrudApiService);
  private datasetsListingsApi = inject(DatasetsListingsApiService);
  private importDefaults = inject(ImportDefaultsService);

  /** This view's "Advanced" block. The Add Dataset modal reads it to render
   *  the block's toggle in its footer row (#4305). */
  readonly importAdvanced = viewChild(ImportAdvancedComponent);
  /** The Multi-Dataset editor, projected into the Advanced block in place of
   *  the single dataset's fields while :prop:`multiDataset` is on (#4703,
   *  #5230). */
  readonly multiOutputConfig = viewChild(MultiOutputConfigComponent);

  /** Every registered importer (used to resolve the active importer's
   *  ``available_converters_by_media_type`` for the source-specs picker). */
  readonly importers = input<ImporterInfo[]>([]);
  readonly mediaTypes = input<MediaTypeInfo[]>([]);
  readonly guessedMediaType = input('');
  readonly guessedMediaEmbedder = input('');

  /** "Build the 2-D Browse projection at ingest" toggle, shared across
   *  every import flow in the parent modal. */
  readonly buildProjection = input(false);
  readonly buildProjectionChange = output<boolean>();
  readonly mergeNearDuplicates = input(false);
  readonly mergeNearDuplicatesChange = output<boolean>();
  /** The Add Dataset dialog's "Run AutoFind" choice for this import, sent as
   *  ``autofind``; ``null`` (the box is hidden) sends nothing, so the user's
   *  remembered ``autofind_on_import`` setting decides server-side. */
  readonly autofind = input<boolean | null>(null);

  readonly importStarted = output<void>();
  /** Fired with the dataset type whose Import Defaults the form has just
   *  applied, so the modal, which owns the two toggles above, can apply that
   *  type's saved ones. */
  readonly typeDefaultsApplied = output<string>();

  readonly selectedImporter = signal<ImporterInfo | null>(null);
  /** The form's field values, as the template and :prop:`canSubmit` read
   *  them: a copy of :attr:`workingValues`, re-published after every write
   *  to it. */
  readonly formValues = signal<Record<string, any>>({});
  /** The same values as one stable, mutable object: what
   *  :class:`DynamicFieldOptions` reads its ``depends_on`` snapshot from,
   *  and writes a blanked or auto-selected value into once the options
   *  request returns.  Write it through :meth:`setFormValue`, or follow the
   *  write with :meth:`publishFormValues`. */
  private workingValues: Record<string, any> = {};
  readonly selectedFile = signal<File | null>(null);
  /** The media-type dropdown's options: the importer's own, less Face (see
   *  ``singleDatasetMediaTypes``). */
  readonly mediaTypeOptions = signal<string[]>([]);
  readonly submitting = signal(false);
  readonly error = signal('');
  /** Whether the user has manually edited the generic-form dataset_name
   *  input (so we stop asking the importer to name the dataset for them). */
  private datasetNameDirty = false;
  /** Debounces the ``suggested-name`` round trip; ``switchMap`` drops the
   *  reply to any request the user has already typed past. */
  private readonly suggestedNameRequests = new Subject<void>();

  readonly availableClippers = signal<ClipperInfo[]>([]);
  /** Cleanup gates available for the current media type, and the subset the
   *  user has enabled (seeded from each cleaner's ``default_enabled``). */
  readonly cleaners = signal<CleanerInfo[]>([]);
  readonly selectedCleaners = signal<CleanerSelection[]>([]);
  readonly selectedClipper = signal('');
  readonly clipperParamValues = signal<Record<string, number | string>>({});

  readonly availableEmbedders = signal<EmbedderInfo[]>([]);
  readonly selectedEmbedder = signal('');
  readonly selectedPatchEmbedder = signal('');
  readonly selectedStructuralEmbedder = signal('');

  readonly sourceSpecs = signal<SourceSpec[]>([]);

  /** Multi-Dataset mode (#4703): several datasets from one run of the
   *  importer, one per ticked category in :prop:`outputDrafts`. */
  readonly multiDataset = signal(false);
  readonly outputDrafts = signal<OutputDraft[]>([]);
  /** The category whose row opened the clipper chooser, or ``null`` when the
   *  single-dataset Advanced block did. */
  private clipperChooserCategory: string | null = null;

  /** Option lists for the selected importer's ``dynamic_options`` fields.
   *  Auto-selecting an option is a form change like any other, and it is
   *  exactly the case the importer's own naming exists for: only it can turn
   *  the opaque option value back into a readable label.  The helper writes
   *  its pick into :attr:`workingValues`, so it is published from here. */
  readonly fieldOptions = new DynamicFieldOptions(
    (key, values) => this.datasetsCrudApi.getImporterFieldOptions(this.selectedImporter()!.name, key, values),
    () => {
      this.publishFormValues();
      this.requestSuggestedDatasetName();
    },
  );

  /** Lists a folder of one of the selected importer's ``plugin_path`` trees. */
  readonly fetchFieldListing: FieldListingFetcher = (key, path, values) =>
    this.datasetsCrudApi.getImporterFieldListing(this.selectedImporter()!.name, key, path, values);

  readonly clipperChooserOpen = signal(false);
  readonly clipperChooserClippers = signal<ClipperInfo[]>([]);

  constructor() {
    this.suggestedNameRequests
      .pipe(
        debounceTime(SUGGESTED_NAME_DEBOUNCE_MS),
        // The user may have named the dataset since this request was armed,
        // in which case there is nothing left to suggest.
        filter(() => !this.datasetNameDirty),
        switchMap(() => {
          const importer = this.selectedImporter();
          if (!importer) return EMPTY;
          return this.datasetsCrudApi
            .getImporterSuggestedName(importer.name, this.suggestedNameValues())
            // A name hint is never worth an error banner: on failure the box
            // just keeps whatever it already showed.
            .pipe(catchError(() => EMPTY));
        }),
        takeUntilDestroyed(),
      )
      .subscribe((res) => {
        // The user may have started typing while the request was in flight.
        if (this.datasetNameDirty) return;
        const suggested = (res.dataset_name || '').trim();
        if (!suggested) return;
        this.setFormValue('dataset_name', suggested);
      });
  }

  /** Set one field's value: the write every widget's change handler makes. */
  setFormValue(key: string, value: unknown): void {
    this.workingValues[key] = value;
    this.publishFormValues();
  }

  private publishFormValues(): void {
    this.formValues.set({ ...this.workingValues });
  }

  /** The form snapshot sent to ``suggested-name``: declared field values
   *  only, minus ``dataset_name`` itself (the importer is being asked what
   *  it would pick, not handed the answer). */
  private suggestedNameValues(): Record<string, unknown> {
    const values: Record<string, unknown> = {};
    for (const field of this.selectedImporter()?.fields || []) {
      if (field.key === 'dataset_name') continue;
      const raw = this.formValues()[field.key];
      if (raw === undefined || raw === null || raw === '') continue;
      values[field.key] = raw;
    }
    return values;
  }

  /** The active importer's renderable fields. ``hidden`` fields keep their
   *  seeded default in ``formValues`` and are still submitted; they just
   *  get no widget. A field whose ``visible_when`` fails on ``formValues``
   *  gets none either, and :prop:`canSubmit` stops requiring it. */
  get visibleImporterFields(): ImporterField[] {
    return visibleFields((this.selectedImporter()?.fields ?? []) as ImporterField[], this.formValues());
  }

  get effectiveSoloMediaType(): string | null {
    return this.importDefaults.effectiveSoloMediaType;
  }

  get effectiveSoloFolderName(): string {
    return this.importDefaults.effectiveSoloFolderName(this.mediaTypes());
  }

  get mediaTypeOptionLabels(): Record<string, string> {
    return mediaTypeOptionLabels(this.mediaTypes());
  }

  get mediaTypeLabels(): Record<string, string> {
    return mediaTypeLabels(this.mediaTypes());
  }

  get mediaTypeOptionIcons(): Record<string, string> {
    return mediaTypeOptionIcons(this.mediaTypes());
  }

  lockedEmbedderFor(mediaTypeFolderOrTypeId: string, embedders: EmbedderInfo[]): string {
    return this.importDefaults.lockedEmbedderFor(mediaTypeFolderOrTypeId, this.mediaTypes(), embedders);
  }

  /** Open this picker for *importer* (an importer whose ``picker_view``
   *  is the generic ``"form"``, or unset). */
  open(importer: ImporterInfo): void {
    this.selectedImporter.set(importer);
    this.workingValues = {};
    this.error.set('');
    this.multiDataset.set(false);
    this.outputDrafts.set([]);
    this.selectedClipper.set('');
    this.availableClippers.set([]);
    this.clipperParamValues.set({});
    this.selectedEmbedder.set('');
    this.availableEmbedders.set([]);
    this.fieldOptions.reset();
    this.datasetNameDirty = false;

    if (importer.fields) {
      for (const field of importer.fields) {
        if (field.default !== undefined && field.default !== '') {
          this.workingValues[field.key] = field.default;
        } else if (
          field.field_type === 'select' &&
          !field.dynamic_options &&
          !field.allow_free_text &&
          (field.options?.length ?? 0) > 0
        ) {
          this.workingValues[field.key] = field.options![0];
        }
      }
    }

    const mediaTypeField = importer.fields?.find((f) => f.key === 'media_type');
    const options = singleDatasetMediaTypes(this.mediaTypes(), mediaTypeField?.options || []);
    this.mediaTypeOptions.set(options);
    const guessedMediaType = this.guessedMediaType();
    if (mediaTypeField && guessedMediaType) {
      const folderName = toFolderName(this.mediaTypes(), guessedMediaType);
      if (folderName && options.includes(folderName)) {
        this.workingValues['media_type'] = folderName;
      }
    }

    if (mediaTypeField && this.effectiveSoloFolderName) {
      if (options.includes(this.effectiveSoloFolderName)) {
        this.workingValues['media_type'] = this.effectiveSoloFolderName;
      }
    }

    this.publishFormValues();

    if (mediaTypeField) {
      const defaultType = this.formValues()['media_type'] || mediaTypeField.default || '';
      this.loadClippers(defaultType);
      this.loadCleaners(defaultType);
      this.loadEmbedders(defaultType);
    }

    this.resetSourceSpecs();
    this.applyTypeDefaults();

    this.fieldOptions.refreshAll(importer.fields || [], this.workingValues);

    // Importers whose defaults already describe a dataset (a preselected
    // select, a remembered path) get named before the user touches
    // anything; the rest just get their display name back.
    this.requestSuggestedDatasetName();
  }

  onMediaTypeChange(mediaType: string): void {
    this.setFormValue('media_type', mediaType);
    this.loadClippers(mediaType);
    this.loadCleaners(mediaType);
    this.loadEmbedders(mediaType);
    this.resetSourceSpecs();
    this.applyTypeDefaults();
    this.onFieldChanged('media_type');
  }

  /** Apply what the current type's Import Defaults say outside the single
   *  dataset's fields (those load with their option lists): open the
   *  Multi-Dataset editor on the saved kinds, and hand the type to the modal
   *  for the two whole-import toggles. */
  private applyTypeDefaults(): void {
    const typeId = this.outputTypeId;
    if (!this.multiDataset() && this.supportsMultiOutput && !this.effectiveSoloMediaType) {
      const fresh = buildOutputDrafts(this.mediaTypes(), this.convertersByType);
      const drafts = this.importDefaults.savedMultiDatasetDrafts(typeId, this.mediaTypes(), fresh);
      if (drafts) {
        this.multiDataset.set(true);
        this.outputDrafts.set(drafts);
      }
    }
    this.typeDefaultsApplied.emit(typeId);
  }

  /** Called whenever a form field value changes.  Refreshes options for
   *  every dynamic-options field whose ``depends_on`` includes
   *  *changedKey*, clears the dependent field's now-stale value, and
   *  re-derives ``dataset_name`` unless the user has typed one. */
  onFieldChanged(changedKey: string): void {
    const importer = this.selectedImporter();
    if (!importer?.fields) return;
    // Blanks each dependent field's value in `workingValues`.
    this.fieldOptions.refreshDependentsOf(changedKey, importer.fields, this.workingValues);
    this.publishFormValues();
    if (changedKey !== 'dataset_name') {
      this.requestSuggestedDatasetName();
    }
  }

  onDatasetNameInput(value: string): void {
    this.setFormValue('dataset_name', value);
    this.datasetNameDirty = true;
  }

  /** A ``server_path`` or ``plugin_path`` field's path was typed or picked. */
  onServerPathSelected(key: string, path: string): void {
    this.setFormValue(key, path);
    this.onFieldChanged(key);
  }

  /** Ask the importer to name the dataset these form values describe.
   *
   *  The suggestion is computed server-side by the importer's
   *  ``default_display_name``, so it is exactly the name the import would
   *  fall back to if the box were left blank -- and an importer that maps
   *  an opaque selection (an id, a saved-query key) onto a human-readable
   *  label can surface that label here, which no client-side derivation
   *  could work out.  No-ops once the user has typed a name of their own. */
  private requestSuggestedDatasetName(): void {
    if (this.datasetNameDirty) return;
    this.suggestedNameRequests.next();
  }

  /** Fetch the cleanup gates registered for *mediaType* and seed the
   *  selection from the saved import default, else each cleaner's
   *  ``default_enabled`` flag. */
  private loadCleaners(mediaType: string): void {
    if (!mediaType) {
      this.cleaners.set([]);
      this.selectedCleaners.set([]);
      return;
    }
    this.datasetsListingsApi.getCleaners(mediaType).subscribe({
      next: (cleaners) => {
        this.cleaners.set(cleaners);
        this.selectedCleaners.set(this.importDefaults.defaultCleanerSelection(cleaners, mediaType, this.mediaTypes()));
      },
    });
  }

  private loadClippers(mediaType: string): void {
    if (!mediaType) {
      this.availableClippers.set([]);
      this.selectedClipper.set('');
      return;
    }
    this.datasetsListingsApi.getClippers(mediaType).subscribe({
      next: (clippers) => {
        this.availableClippers.set(clippers);
        const chosen = this.importDefaults.chooseClipperForType(clippers, mediaType, this.mediaTypes());
        this.selectedClipper.set(chosen.name);
        if (chosen.params !== null) {
          this.clipperParamValues.set(chosen.params);
        } else {
          this.resetClipperParams();
        }
      },
    });
  }

  onClipperChange(clipperName: string): void {
    this.selectedClipper.set(clipperName);
    this.resetClipperParams();
  }

  get selectedClipperParams(): ClipperParameter[] {
    const clipper = this.availableClippers().find((c) => c.name === this.selectedClipper());
    return clipper?.parameters || [];
  }

  private resetClipperParams(): void {
    const next: Record<string, number | string> = {};
    for (const param of this.selectedClipperParams) {
      next[param.key] = param.default;
    }
    this.clipperParamValues.set(next);
  }

  private loadEmbedders(mediaType: string): void {
    this.selectedPatchEmbedder.set('');
    this.selectedStructuralEmbedder.set('');
    if (!mediaType) {
      this.availableEmbedders.set([]);
      this.selectedEmbedder.set('');
      return;
    }
    this.datasetsListingsApi.getEmbedders(mediaType).subscribe({
      next: (embedders) => {
        this.availableEmbedders.set(embedders);
        this.selectedEmbedder.set(
          this.importDefaults.chooseEmbedderForType(embedders, mediaType, this.mediaTypes(), this.guessedMediaEmbedder()),
        );
      },
    });
  }

  onFileSelected(event: Event, fieldName: string): void {
    const input = event.target as HTMLInputElement;
    if (input.files && input.files.length > 0) {
      this.selectedFile.set(input.files[0]);
      this.setFormValue(fieldName, input.files[0].name);
      this.requestSuggestedDatasetName();
    }
  }

  get outputTypeId(): string {
    return toTypeId(this.mediaTypes(), String(this.formValues()['media_type'] || ''));
  }

  /** Whether the Multi-Dataset box is offered for the active importer. */
  get supportsMultiOutput(): boolean {
    return isMultiOutputImporter(this.selectedImporter());
  }

  get convertersByType(): Record<string, ConverterInfo[]> {
    return convertersByTypeOf(this.selectedImporter());
  }

  /** Switch between the single-dataset form and the Multi-Dataset editor.
   *  Entering multi mode seeds one row per category and ticks the type the
   *  dropdown had picked, so the user starts from the dataset they were
   *  already about to make. */
  setMultiDataset(on: boolean): void {
    this.multiDataset.set(on);
    if (on && this.outputDrafts().length === 0) {
      this.outputDrafts.set(tickCategory(buildOutputDrafts(this.mediaTypes(), this.convertersByType), this.outputTypeId));
    }
  }

  onOutputDraftsChange(drafts: OutputDraft[]): void {
    this.outputDrafts.set(drafts);
  }

  /** Whether the import has something to make: always in single mode, at
   *  least one ticked category in multi mode. */
  get hasOutputs(): boolean {
    return !this.multiDataset() || this.outputDrafts().some((d) => d.checked);
  }

  /** The ticked rows' kinds (``"Image, Document"``) for the line that stands
   *  in for the media-type dropdown in multi mode, the list itself being
   *  under Advanced (#5230). */
  get multiDatasetSummary(): string {
    return checkedKindsSummary(this.outputDrafts(), this.mediaTypes());
  }

  get availableConverters(): ConverterInfo[] {
    if (!this.selectedImporter()) return [];
    return availableConvertersFor(this.importers(), this.selectedImporter()!.name, this.outputTypeId);
  }

  resetSourceSpecs(): void {
    this.sourceSpecs.set(this.importDefaults.specsListWithDefaultsFor(this.mediaTypes(), this.outputTypeId, this.availableConverters));
  }

  onSpecsChange(specs: SourceSpec[]): void {
    this.sourceSpecs.set(specs);
  }

  /** The next step before the footer's Import button can run, or ``''`` once
   *  it can: the first required field on the active importer still without a
   *  value (``"Path is required"``), then a Multi-Dataset list with nothing
   *  ticked. The button's disabled state and its tooltip both read this, so
   *  a disabled Import always says why (#5533). */
  readonly submitBlocker = computed(() => {
    const fields = this.selectedImporter()?.fields ?? [];
    const values = this.formValues();
    const inactive = inactiveFieldKeys(fields, values);
    for (const f of fields) {
      if (!f.required || inactive.has(f.key)) continue;
      if (f.key === 'media_type' && this.multiDataset()) continue;
      const missing =
        f.field_type === 'file' ? !this.selectedFile() : values[f.key] === undefined || values[f.key] === null || String(values[f.key]).trim() === '';
      if (missing) return `${f.label || f.key} is required`;
    }
    if (!this.hasOutputs) return 'Tick at least one kind of media to import';
    return '';
  });

  /** True when every required field on the active importer has a value and
   *  there is something to make: :prop:`submitBlocker` has nothing to say. */
  readonly canSubmit = computed(() => !this.submitBlocker());

  openClipperChooser(): void {
    this.clipperChooserCategory = null;
    this.clipperChooserClippers.set(this.availableClippers());
    this.clipperChooserOpen.set(true);
  }

  /** A Multi-Dataset row asked for the chooser: open it on that row's clippers. */
  openClipperChooserFor(request: { category: string; clippers: ClipperInfo[] }): void {
    this.clipperChooserCategory = request.category;
    this.clipperChooserClippers.set(request.clippers);
    this.clipperChooserOpen.set(true);
  }

  onClipperChooserSelected(selection: ClipperSelection): void {
    this.clipperChooserOpen.set(false);
    if (this.clipperChooserCategory !== null) {
      this.multiOutputConfig()?.setClipper(this.clipperChooserCategory, selection.name, selection.params);
      this.clipperChooserCategory = null;
      return;
    }
    this.selectedClipper.set(selection.name);
    this.clipperParamValues.set({ ...selection.params });
  }

  onClipperChooserCancelled(): void {
    this.clipperChooserOpen.set(false);
    if (this.clipperChooserCategory !== null) {
      // The row keeps the clipper it had.
      this.clipperChooserCategory = null;
      return;
    }
    const clippers = this.clipperChooserClippers();
    const defaultClipper = clippers.find((c) => c.name.endsWith('_default')) || clippers[0];
    this.selectedClipper.set(defaultClipper?.name || '');
    this.resetClipperParams();
  }

  submit(): void {
    const importer = this.selectedImporter();
    if (!importer) return;
    this.submitting.set(true);
    this.error.set('');

    const submitValues = { ...this.formValues() };
    if (this.multiDataset()) {
      // One dataset per ticked category; each row carries its own embedders,
      // clipper, cleanup and include rows, so none of the single-dataset
      // settings ride along.  ``media_type`` still names the first output's
      // type for importers whose field requires a value.
      const outputs = outputsFromDrafts(this.outputDrafts());
      submitValues['outputs'] = outputs;
      submitValues['media_type'] = toFolderName(this.mediaTypes(), outputs[0]?.media_type || '') || this.formValues()['media_type'];
    } else {
      if (this.selectedClipper()) {
        submitValues['clipper'] = this.selectedClipper();
        if (this.selectedClipperParams.length > 0 && Object.keys(this.clipperParamValues()).length > 0) {
          submitValues['clipper_params'] = { ...this.clipperParamValues() };
        }
      }
      if (this.selectedEmbedder()) {
        submitValues['embedder'] = this.selectedEmbedder();
      }
      const embedders = composeEmbedders(this.selectedEmbedder(), this.selectedPatchEmbedder(), this.selectedStructuralEmbedder());
      if (embedders) {
        submitValues['embedders'] = embedders;
      }
      if (this.selectedCleaners().length > 0) {
        submitValues['cleaners'] = this.selectedCleaners();
      }
      if (this.sourceSpecs().length > 0) {
        submitValues['source_specs'] = this.sourceSpecs();
      }
    }
    submitValues['build_projection'] = this.buildProjection() ? 'true' : 'false';
    submitValues['merge_near_duplicates'] = this.mergeNearDuplicates() ? 'true' : 'false';
    const autofind = this.autofind();
    if (autofind !== null) submitValues['autofind'] = autofind ? 'true' : 'false';

    const fileField = importer.fields?.find((f) => f.field_type === 'file');
    const file = this.selectedFile();
    if (fileField && file) {
      this.datasetsCrudApi.loadFile(file, this.buildProjection(), autofind).subscribe({
        next: () => {
          this.submitting.set(false);
          this.offerSaveImportDefaults();
          this.importStarted.emit();
        },
        error: (err) => {
          this.submitting.set(false);
          this.error.set(apiErrorMessage(err, 'Import failed'));
        },
      });
    } else {
      this.datasetsCrudApi.runImporter(importer.name, submitValues).subscribe({
        next: () => {
          this.submitting.set(false);
          this.offerSaveImportDefaults();
          this.importStarted.emit();
        },
        error: (err) => {
          this.submitting.set(false);
          this.error.set(apiErrorMessage(err, 'Import failed'));
        },
      });
    }
  }

  private offerSaveImportDefaults(): void {
    const typeId = this.outputTypeId;
    const cfg = this.multiDataset()
      ? this.importDefaults.snapshotMultiDatasetConfig(
          typeId,
          this.mediaTypes(),
          this.outputDrafts(),
          this.buildProjection(),
          this.mergeNearDuplicates(),
        )
      : {
          ...this.importDefaults.snapshotImportConfig(
            typeId,
            this.selectedEmbedder(),
            this.selectedClipper(),
            this.clipperParamValues(),
            this.sourceSpecs(),
            this.availableEmbedders(),
            this.availableClippers(),
            this.selectedCleaners(),
            this.cleaners(),
          ),
          ...this.importDefaults.snapshotIngestToggles(this.buildProjection(), this.mergeNearDuplicates()),
        };
    this.importDefaults.maybeOfferSaveImportDefaults(typeId, cfg, this.mediaTypes(), {
      embedders: this.availableEmbedders(),
      clippers: this.availableClippers(),
      cleaners: this.cleaners(),
      converters: this.availableConverters,
    });
  }
}
