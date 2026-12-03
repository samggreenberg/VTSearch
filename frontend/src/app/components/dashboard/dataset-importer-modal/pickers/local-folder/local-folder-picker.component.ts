import { ChangeDetectionStrategy, Component, computed, inject, signal, input, output, viewChild } from '@angular/core';

import { FormsModule } from '@angular/forms';
import { ClipperChooserComponent, ClipperSelection } from '../../../clipper-chooser/clipper-chooser.component';
import { ImportAdvancedComponent } from '../../import-advanced/import-advanced.component';
import { DatasetsCrudApiService } from '../../../../../services/datasets-crud-api.service';
import { DatasetsListingsApiService } from '../../../../../services/datasets-listings-api.service';
import { apiErrorMessage } from '../../../../../utils/api-error';
import type { DatasetLoadStartedResponse } from '../../../../../generated/api-client/models/dataset-load-started-response';
import {
  CleanerInfo,
  CleanerSelection,
  ClipperInfo,
  ClipperParameter,
  ConverterInfo,
  EmbedderInfo,
  ImporterInfo,
  DetectMediaTypeResponse,
  MediaTypeInfo,
  SourceSpec,
} from '../../../../../models/api.models';
import { ImportDefaultsService } from '../shared/import-defaults.service';
import {
  autofillFromDetection,
  availableConvertersFor,
  composeEmbedders,
  detectFromFiles,
  detectionHint,
  mediaTypeLabels,
  mediaTypeOptionIcons,
  mediaTypeOptionLabels,
  readRecursiveDefault,
  singleDatasetMediaTypes,
  toFolderName,
  toTypeId,
} from '../shared/media-type.util';
import {
  OutputDraft,
  buildOutputDrafts,
  checkedKindsSummary,
  convertersByTypeOf,
  isMultiOutputImporter,
  outputsFromDrafts,
  tickCategory,
  tickDetectedCategories,
} from '../shared/multi-output.util';
import { MultiOutputConfigComponent } from '../../multi-output-config/multi-output-config.component';
import { Observable } from 'rxjs';

/** Local-folder / local-files picker view: the user drops (or browses
 *  to) a folder or a single paths file from the machine running the
 *  browser.  Both importers ("Folder" and "Files") share this one
 *  component; :prop:`pickerKind` (derived from the selected importer's
 *  name in :meth:`open`) picks which sub-flow is active.
 *
 *  Sits behind the shared ``<vt-source-picker>`` chrome, which owns the
 *  dropzone widget itself; this component owns everything around it
 *  (media-type select, recursive checkbox, dataset name, Advanced
 *  block) via the ``lfInfo`` / ``lfBefore`` / ``lfAfter`` projection
 *  slots, plus the upload/submit logic. */
@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-local-folder-picker',
  standalone: true,
  imports: [FormsModule, ImportAdvancedComponent, MultiOutputConfigComponent, ClipperChooserComponent],
  templateUrl: './local-folder-picker.component.html',
  styleUrl: './local-folder-picker.component.scss',
})
export class LocalFolderPickerComponent {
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

  readonly importers = input<ImporterInfo[]>([]);
  readonly mediaTypes = input<MediaTypeInfo[]>([]);
  readonly guessedMediaType = input('');
  readonly guessedMediaEmbedder = input('');

  readonly buildProjection = input(false);
  readonly buildProjectionChange = output<boolean>();
  readonly mergeNearDuplicates = input(false);
  readonly mergeNearDuplicatesChange = output<boolean>();
  /** The Add Dataset dialog's "Run AutoFind" choice for this import, sent as
   *  ``autofind``; ``null`` (the box is hidden) sends nothing, so the user's
   *  remembered ``autofind_on_import`` setting decides server-side. */
  readonly autofind = input<boolean | null>(null);

  readonly importStarted = output<void>();
  /** Fired with the dataset type whose Import Defaults the picker has just
   *  applied, so the modal, which owns the two toggles above, can apply that
   *  type's saved ones. */
  readonly typeDefaultsApplied = output<string>();

  readonly selectedImporter = signal<ImporterInfo | null>(null);

  /** ``"folder"`` opens a directory picker (Local Folder card), ``"files"``
   *  opens a multi-file picker (Local Files card).  Bound (via the
   *  parent) onto the sibling ``<vt-source-picker>``, hence a signal. */
  readonly pickerKind = signal<'folder' | 'files'>('folder');
  /** Picked files.  Same cross-component binding requirement as
   *  :prop:`pickerKind`. */
  readonly files = signal<File[]>([]);
  /** Set from :meth:`onFilesDropped`, invoked via a listener bound on
   *  the sibling `<vt-source-picker>` in the parent's template - a
   *  signal so this component's own `detectionHint()` read notifies
   *  correctly regardless of ancestor-marking. */
  readonly detection = signal<DetectMediaTypeResponse | null>(null);
  readonly submitting = signal(false);
  readonly error = signal('');
  readonly recursive = signal(true);
  /** Follows the picked folder's (or paths file's) name until the user types
   *  a name of their own (``datasetNameDirty``). */
  readonly datasetName = signal('');
  private datasetNameDirty = false;

  readonly mediaType = signal('');
  readonly mediaTypeOptions = signal<string[]>([]);
  readonly embedders = signal<EmbedderInfo[]>([]);
  readonly selectedEmbedder = signal('');
  readonly selectedPatchEmbedder = signal('');
  readonly selectedStructuralEmbedder = signal('');
  readonly clippers = signal<ClipperInfo[]>([]);
  /** Cleanup gates available for the current media type, and the subset the
   *  user has enabled (seeded from each cleaner's ``default_enabled``). */
  readonly cleaners = signal<CleanerInfo[]>([]);
  readonly selectedCleaners = signal<CleanerSelection[]>([]);
  readonly selectedClipper = signal('');
  /** The selected clipper's parameters, whichever way it was picked (the
   *  type's default, or the clipper chooser). */
  readonly clipperParams = computed<ClipperParameter[]>(
    () => this.clippers().find((c) => c.name === this.selectedClipper())?.parameters || [],
  );
  readonly clipperParamValues = signal<Record<string, number | string>>({});

  readonly sourceSpecs = signal<SourceSpec[]>([]);

  /** Multi-Dataset mode (#4703): one dataset per ticked category of
   *  :prop:`outputDrafts`, all from the one upload.  Read by the parent modal
   *  (the footer toggle and the Import button), hence signals. */
  readonly multiDataset = signal(false);
  readonly outputDrafts = signal<OutputDraft[]>([]);
  /** The category whose row opened the clipper chooser, or ``null`` when the
   *  single-dataset Advanced block did. */
  private clipperChooserCategory: string | null = null;

  readonly clipperChooserOpen = signal(false);
  readonly clipperChooserClippers = signal<ClipperInfo[]>([]);

  get effectiveSoloMediaType(): string | null {
    return this.importDefaults.effectiveSoloMediaType;
  }

  get effectiveSoloFolderName(): string {
    return this.importDefaults.effectiveSoloFolderName(this.mediaTypes());
  }

  get mediaTypeOptionLabels(): Record<string, string> {
    return mediaTypeOptionLabels(this.mediaTypes());
  }

  get mediaTypeOptionIcons(): Record<string, string> {
    return mediaTypeOptionIcons(this.mediaTypes());
  }

  get mediaTypeLabels(): Record<string, string> {
    return mediaTypeLabels(this.mediaTypes());
  }

  lockedEmbedderFor(mediaTypeFolderOrTypeId: string, embedders: EmbedderInfo[]): string {
    return this.importDefaults.lockedEmbedderFor(mediaTypeFolderOrTypeId, this.mediaTypes(), embedders);
  }

  detectionHint(): string {
    return detectionHint(this.mediaTypes(), this.detection());
  }

  /** First selected file's webkitRelativePath top-level segment, for display. */
  get folderName(): string {
    const files = this.files();
    if (files.length === 0) return '';
    const rel = (files[0] as any).webkitRelativePath as string | undefined;
    if (!rel) return '';
    const idx = rel.indexOf('/');
    return idx >= 0 ? rel.slice(0, idx) : rel;
  }

  open(importer: ImporterInfo | null): void {
    this.selectedImporter.set(importer);
    this.pickerKind.set(importer?.name === 'local_files' ? 'files' : 'folder');
    this.files.set([]);
    this.detection.set(null);
    this.error.set('');
    this.submitting.set(false);
    this.recursive.set(readRecursiveDefault(importer));
    this.datasetName.set('');
    this.datasetNameDirty = false;
    this.multiDataset.set(false);
    this.outputDrafts.set([]);

    const folderImporter = this.importers().find((imp) => imp.name === 'server_folder');
    const mtField = folderImporter?.fields?.find((f) => f.key === 'media_type');
    const options = singleDatasetMediaTypes(this.mediaTypes(), mtField?.options || []);
    this.mediaTypeOptions.set(options);

    const guessedFolder = toFolderName(this.mediaTypes(), this.guessedMediaType());
    if (guessedFolder && options.includes(guessedFolder)) {
      this.mediaType.set(guessedFolder);
    } else {
      this.mediaType.set(mtField?.default || options[0] || 'audio');
    }

    if (this.effectiveSoloFolderName && options.includes(this.effectiveSoloFolderName)) {
      this.mediaType.set(this.effectiveSoloFolderName);
    }

    this.loadEmbedders(this.mediaType());
    this.loadClippers(this.mediaType());
    this.loadCleaners(this.mediaType());
    this.resetSourceSpecs();
    this.applyTypeDefaults();
  }

  /** Invoked via a listener bound on the sibling `<vt-source-picker>`
   *  in the parent's template (the drop-zone lives in its rendered
   *  chrome), so this component isn't on the ancestor-marked dirty
   *  path; every field it writes is a signal, which repaints this view
   *  on its own. */
  onFilesDropped(files: File[]): void {
    if (files.length === 0) {
      this.files.set([]);
      this.detection.set(null);
      return;
    }
    if (this.pickerKind() === 'files') {
      this.files.set([files[0]]);
      this.detection.set(null);
      this.error.set('');
      if (!this.datasetNameDirty) {
        this.datasetName.set(this.derivedDatasetName());
      }
      return;
    }
    this.files.set(files);
    this.error.set('');
    if (!this.datasetNameDirty) {
      this.datasetName.set(this.derivedDatasetName());
    }
    this.detection.set(detectFromFiles(this.mediaTypes(), this.files(), this.recursive()));
    this.applyDetection();
  }

  onRecursiveChange(recursive: boolean): void {
    this.recursive.set(recursive);
    if (this.files().length > 0) {
      this.detection.set(detectFromFiles(this.mediaTypes(), this.files(), recursive));
      this.applyDetection();
    }
  }

  private applyDetection(): void {
    const detection = this.detection();
    if (!detection) return;
    if (this.multiDataset()) {
      this.outputDrafts.set(tickDetectedCategories(this.outputDrafts(), detection, this.mediaTypes()));
    }
    const { mediaType, sourceSpecs } = autofillFromDetection(this.mediaTypes(), detection, this.mediaTypeOptions(), (typeId) =>
      availableConvertersFor(this.importers(), 'server_folder', typeId),
    );
    if (mediaType && mediaType !== this.mediaType()) {
      this.mediaType.set(mediaType);
      this.loadEmbedders(mediaType);
      this.loadClippers(mediaType);
      this.loadCleaners(mediaType);
      this.applyTypeDefaults();
    }
    if (sourceSpecs) {
      this.sourceSpecs.set(sourceSpecs);
    }
  }

  private derivedDatasetName(): string {
    if (this.pickerKind() === 'folder' && this.folderName) {
      return this.folderName;
    }
    const files = this.files();
    if (files.length === 1) {
      const name = files[0].name || '';
      const dot = name.lastIndexOf('.');
      return dot > 0 ? name.slice(0, dot) : name;
    }
    return '';
  }

  onDatasetNameInput(value: string): void {
    this.datasetName.set(value);
    this.datasetNameDirty = true;
  }

  onMediaTypeChange(mediaType: string): void {
    this.mediaType.set(mediaType);
    this.loadEmbedders(mediaType);
    this.loadClippers(mediaType);
    this.loadCleaners(mediaType);
    this.resetSourceSpecs();
    this.applyTypeDefaults();
  }

  /** Apply what the current type's Import Defaults say outside the single
   *  dataset's fields (those load with their option lists): open the
   *  Multi-Dataset editor on the saved kinds, plus whatever the dropped files
   *  were found to be, and hand the type to the modal for the two
   *  whole-import toggles. */
  private applyTypeDefaults(): void {
    const typeId = this.outputTypeId;
    if (!this.multiDataset() && this.supportsMultiOutput && !this.effectiveSoloMediaType) {
      const fresh = buildOutputDrafts(this.mediaTypes(), this.convertersByType);
      const drafts = this.importDefaults.savedMultiDatasetDrafts(typeId, this.mediaTypes(), fresh);
      if (drafts) {
        this.multiDataset.set(true);
        this.outputDrafts.set(tickDetectedCategories(drafts, this.detection(), this.mediaTypes()));
      }
    }
    this.typeDefaultsApplied.emit(typeId);
  }

  private loadEmbedders(mediaType: string): void {
    this.selectedPatchEmbedder.set('');
    this.selectedStructuralEmbedder.set('');
    if (!mediaType) {
      this.embedders.set([]);
      this.selectedEmbedder.set('');
      return;
    }
    this.datasetsListingsApi.getEmbedders(mediaType).subscribe({
      next: (embedders) => {
        this.embedders.set(embedders);
        this.selectedEmbedder.set(
          this.importDefaults.chooseEmbedderForType(embedders, mediaType, this.mediaTypes(), this.guessedMediaEmbedder()),
        );
      },
    });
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
      this.clippers.set([]);
      this.selectedClipper.set('');
      return;
    }
    this.datasetsListingsApi.getClippers(mediaType).subscribe({
      next: (clippers) => {
        this.clippers.set(clippers);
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

  private resetClipperParams(): void {
    const next: Record<string, number | string> = {};
    for (const param of this.clipperParams()) {
      next[param.key] = param.default;
    }
    this.clipperParamValues.set(next);
  }

  get outputTypeId(): string {
    return toTypeId(this.mediaTypes(), this.mediaType());
  }

  get availableConverters(): ConverterInfo[] {
    return availableConvertersFor(this.importers(), 'server_folder', this.outputTypeId);
  }

  /** The server-side importer the upload is handed to. */
  private get backingImporter(): ImporterInfo | undefined {
    const name = this.pickerKind() === 'files' ? 'server_files' : 'server_folder';
    return this.importers().find((imp) => imp.name === name);
  }

  /** Whether the Multi-Dataset box is offered: the backing importer says so. */
  get supportsMultiOutput(): boolean {
    return isMultiOutputImporter(this.backingImporter);
  }

  get convertersByType(): Record<string, ConverterInfo[]> {
    return convertersByTypeOf(this.backingImporter);
  }

  /** Switch between the single-dataset form and the Multi-Dataset editor.
   *  Entering multi mode seeds one row per category, ticks the type the
   *  dropdown had picked, and ticks whatever the dropped files were found to be. */
  setMultiDataset(on: boolean): void {
    this.multiDataset.set(on);
    if (on && this.outputDrafts().length === 0) {
      const seeded = tickCategory(buildOutputDrafts(this.mediaTypes(), this.convertersByType), this.outputTypeId);
      this.outputDrafts.set(tickDetectedCategories(seeded, this.detection(), this.mediaTypes()));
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

  /** The next step before the footer's Upload & Import button can run, or
   *  ``''`` once it can: the button's disabled state and its tooltip both
   *  read this, so a disabled button always says why (#5533). */
  get submitBlocker(): string {
    if (this.files().length === 0) {
      return this.pickerKind() === 'files' ? 'Choose a paths file to upload' : 'Choose a folder to upload';
    }
    if (!this.hasOutputs) return 'Tick at least one kind of media to import';
    return '';
  }

  /** The ticked rows' kinds (``"Image, Document"``) for the line that stands
   *  in for the media-type dropdown in multi mode, the list itself being
   *  under Advanced (#5230). */
  get multiDatasetSummary(): string {
    return checkedKindsSummary(this.outputDrafts(), this.mediaTypes());
  }

  private resetSourceSpecs(): void {
    this.sourceSpecs.set(this.importDefaults.specsListWithDefaultsFor(this.mediaTypes(), this.outputTypeId, this.availableConverters));
  }

  onSpecsChange(specs: SourceSpec[]): void {
    this.sourceSpecs.set(specs);
  }

  openClipperChooser(): void {
    this.clipperChooserCategory = null;
    this.clipperChooserClippers.set(this.clippers());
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
    if (this.files().length === 0) {
      this.error.set(this.pickerKind() === 'files' ? 'Please select a paths file to upload.' : 'Please select a folder to upload.');
      return;
    }
    if (!this.hasOutputs) {
      this.error.set('Tick at least one kind of media to import.');
      return;
    }
    if (this.pickerKind() === 'files') {
      this.submitFiles();
      return;
    }
    this.submitFolder();
  }

  private submitFolder(): void {
    let filesToUpload = this.files();
    if (!this.recursive()) {
      filesToUpload = filesToUpload.filter((file) => {
        const rel = ((file as any).webkitRelativePath as string | undefined) || '';
        return rel.split('/').length <= 2;
      });
      if (filesToUpload.length === 0) {
        this.error.set('No files at the top level of the selected folder. Enable "Include subfolders" to import nested files.');
        return;
      }
    }

    this.submitting.set(true);
    this.error.set('');

    const formData = new FormData();
    formData.append('media_type', this.mediaType());
    formData.append('recursive', this.recursive() ? 'true' : 'false');
    this.appendCommonFormFields(formData);
    for (const file of filesToUpload) {
      const rel = (file as any).webkitRelativePath as string | undefined;
      formData.append('files', file, rel && rel.length > 0 ? rel : file.name);
    }
    if (!this.multiDataset() && this.sourceSpecs().length > 0) {
      formData.append('source_specs', JSON.stringify(this.sourceSpecs()));
    }

    this.runUpload(this.datasetsCrudApi.importLocalFolder(formData));
  }

  private submitFiles(): void {
    this.submitting.set(true);
    this.error.set('');

    const pathsFile = this.files()[0];
    const formData = new FormData();
    formData.append('media_type', this.mediaType());
    formData.append('paths_file', pathsFile, pathsFile.name);
    this.appendCommonFormFields(formData);
    if (!this.multiDataset() && this.sourceSpecs().length > 0) {
      formData.append('source_specs', JSON.stringify(this.sourceSpecs()));
    }

    this.runUpload(this.datasetsCrudApi.importLocalFiles(formData));
  }

  private runUpload(request: Observable<DatasetLoadStartedResponse>): void {
    request.subscribe({
      next: () => {
        this.submitting.set(false);
        this.offerSaveImportDefaults();
        this.importStarted.emit();
      },
      error: (err) => {
        this.submitting.set(false);
        this.error.set(apiErrorMessage(err, 'Upload failed'));
      },
    });
  }

  private appendCommonFormFields(formData: FormData): void {
    const name = this.datasetName().trim();
    if (name) {
      formData.append('dataset_name', name);
    }
    if (this.multiDataset()) {
      // One dataset per ticked category, each row with its own settings; the
      // single-dataset embedder / clipper / cleanup stay home.
      formData.append('outputs', JSON.stringify(outputsFromDrafts(this.outputDrafts())));
    } else {
      if (this.selectedEmbedder()) {
        formData.append('embedder', this.selectedEmbedder());
      }
      const embedders = composeEmbedders(this.selectedEmbedder(), this.selectedPatchEmbedder(), this.selectedStructuralEmbedder());
      if (embedders) {
        formData.append('embedders', JSON.stringify(embedders));
      }
      if (this.selectedClipper()) {
        formData.append('clipper', this.selectedClipper());
        if (this.clipperParams().length > 0 && Object.keys(this.clipperParamValues()).length > 0) {
          formData.append('clipper_params', JSON.stringify(this.clipperParamValues()));
        }
      }
      if (this.selectedCleaners().length > 0) {
        formData.append('cleaners', JSON.stringify(this.selectedCleaners()));
      }
    }
    formData.append('build_projection', this.buildProjection() ? 'true' : 'false');
    formData.append('merge_near_duplicates', this.mergeNearDuplicates() ? 'true' : 'false');
    const autofind = this.autofind();
    if (autofind !== null) formData.append('autofind', autofind ? 'true' : 'false');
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
            this.embedders(),
            this.clippers(),
            this.selectedCleaners(),
            this.cleaners(),
          ),
          ...this.importDefaults.snapshotIngestToggles(this.buildProjection(), this.mergeNearDuplicates()),
        };
    this.importDefaults.maybeOfferSaveImportDefaults(typeId, cfg, this.mediaTypes(), {
      embedders: this.embedders(),
      clippers: this.clippers(),
      cleaners: this.cleaners(),
      converters: this.availableConverters,
    });
  }
}
