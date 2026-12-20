import {
  ChangeDetectionStrategy,
  Component,
  computed,
  ElementRef,
  inject,
  input,
  OnDestroy,
  output,
  signal,
  viewChild,
} from '@angular/core';
import { rxResource } from '@angular/core/rxjs-interop';

import { ModalComponent } from '../../modal/modal.component';
import { IconComponent } from '../../icon/icon.component';
import { Subscription } from 'rxjs';
import { LabelImportersApiService } from '../../../services/label-importers-api.service';
import { MediasApiService } from '../../../services/medias-api.service';
import { ProgressEventsService } from '../../../services/progress-events.service';
import { VoteStateService } from '../../../services/vote-state.service';
import { ImporterField, LoadingTask } from '../../../models/api.models';
import type { LabelImporterEntry } from '../../../generated/api-client/models/label-importer-entry';
import { apiErrorMessage } from '../../../utils/api-error';
import { FieldOptionsFetcher } from '../../../utils/dynamic-field-options';
import { FieldListingFetcher } from '../../../utils/plugin-field-listing';
import { ProgressBarComponent } from '../../progress-bar/progress-bar.component';
import { formatProgressMessage, progressBarState, type ProgressBarState } from '../../../utils/format-progress';
import {
  EMPTY_PLUGIN_FIELDS_STATE,
  PluginFieldsFormComponent,
  PluginFieldsState,
  seededFieldsState,
} from '../../plugin-fields-form/plugin-fields-form.component';

type ModalView = 'picker' | 'form';

/** Terminal counts an auto-resolve ingest task publishes as `ingest_result`
 *  (see `vtsearch/routes/labels/importers.py::_apply_ingested_labels`). */
interface IngestResult {
  ingested?: number;
  applied?: number;
  unresolved?: number;
  failed?: number;
}

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-label-importer-modal',
  standalone: true,
  imports: [ModalComponent, IconComponent, ProgressBarComponent, PluginFieldsFormComponent],
  templateUrl: './label-importer-modal.component.html',
  styleUrl: './label-importer-modal.component.scss',
})
export class LabelImporterModalComponent implements OnDestroy {
  private labelImportersApi = inject(LabelImportersApiService);
  private mediasApi = inject(MediasApiService);
  private progressEvents = inject(ProgressEventsService);
  private voteState = inject(VoteStateService);

  /** When set, labels are imported directly into this trainable model
   *  instead of into the active dataset's vote state. */
  readonly targetModelName = input<string | null>(null);

  readonly closed = output<void>();
  readonly imported = output<void>();

  // Optional queries: both file inputs live behind `@if (!targetModelName())`,
  // so they resolve to `undefined` when a target model is set.
  readonly addGoodInput = viewChild<ElementRef<HTMLInputElement>>('addGoodInput');
  readonly addBadInput = viewChild<ElementRef<HTMLInputElement>>('addBadInput');

  view: ModalView = 'picker';

  // Eager `rxResource`: loads the label-importer list once on creation, wrapping
  // the generated-client read so the interceptor chain still applies. Mirrors the
  // settings-importer modal; replaces the old `ngOnInit` subscribe so the list
  // commits via a signal (schedules CD under zoneless).
  private readonly importersResource = rxResource({
    stream: () => this.labelImportersApi.list(),
  });
  // Behind `hasValue()`: `value()` throws once the read fails (#5661), which
  // took the "Failed to load" message below down with it.
  readonly importers = computed<LabelImporterEntry[]>(() =>
    (this.importersResource.hasValue() ? this.importersResource.value() : []).filter((imp) => !imp.hidden_from_picker),
  );
  readonly loading = computed(() => this.importersResource.isLoading());
  /** The list read failed, so an empty list says nothing about what exists. */
  readonly listFailed = computed(() => this.importersResource.error() != null);

  selectedImporter: LabelImporterEntry | null = null;
  /** The selected importer's declared fields, set once per selection so the
   *  form re-seeds only when the importer changes. */
  selectedImporterFields: ImporterField[] = [];
  /** What the importer's fields hold, as the form last reported it. */
  readonly fieldsState = signal<PluginFieldsState>(EMPTY_PLUGIN_FIELDS_STATE);
  // Mutation-result state, signalized so the submit/add-to-pile subscribes (and
  // the dynamic-field-option fetches) — all unpatched callbacks under zoneless —
  // schedule CD when they land.
  readonly submitting = signal(false);

  /** Error from a failed import action; the list-load failure is merged in. */
  private readonly importError = signal('');
  readonly error = computed(
    () =>
      this.importError() ||
      (this.importersResource.error() ? 'Failed to load label importers' : ''),
  );
  readonly successMessage = signal('');
  /** Fetches one of the selected importer's ``dynamic_options`` lists. */
  readonly fetchFieldOptions: FieldOptionsFetcher = (key, values) =>
    this.labelImportersApi.getFieldOptions(this.selectedImporter!.name, key, values);
  /** Lists a folder of one of the selected importer's ``plugin_path`` trees. */
  readonly fetchFieldListing: FieldListingFetcher = (key, path, values) =>
    this.labelImportersApi.getFieldListing(this.selectedImporter!.name, key, path, values);
  readonly addingGood = signal(false);
  readonly addingBad = signal(false);

  /** Live snapshot of the background task that pulls in the media of labels
   *  the active dataset didn't have. ``null`` when no ingest is running. */
  readonly ingestTask = signal<LoadingTask | null>(null);
  private ingestSub: Subscription | null = null;
  private closeTimer: ReturnType<typeof setTimeout> | null = null;

  get modalTitle(): string {
    if (this.view === 'form' && this.selectedImporter) {
      return this.selectedImporter.display_name || this.selectedImporter.name;
    }
    const targetModelName = this.targetModelName();
    return targetModelName ? `Import Labels into ${targetModelName}` : 'Import Labels';
  }

  selectImporter(importer: LabelImporterEntry): void {
    this.selectedImporter = importer;
    // The generated LabelImporterEntry types `fields` as an open dict, since
    // plugin field schemas aren't part of the OpenAPI client.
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
    const targetModelName = this.targetModelName();
    const request$ = targetModelName
      ? this.labelImportersApi.runModelImport(
          targetModelName,
          this.selectedImporter.name,
          values,
          file ?? undefined,
          fileFieldKey ?? undefined,
        )
      : this.labelImportersApi.runImport(
          this.selectedImporter.name,
          values,
          file ?? undefined,
          fileFieldKey ?? undefined,
        );

    request$.subscribe({
      next: (res: any) => {
        this.successMessage.set(res.message || `Applied ${res.applied ?? 0} labels`);
        // The labels that already resolved are live now, so refresh the grid
        // even while the auto-resolve pass is still fetching the rest.
        this.imported.emit();

        const ingestTaskId = String(res?.ingest_task_id || '');
        if (ingestTaskId) {
          this.awaitAutoResolve(ingestTaskId, Number(res.applied ?? 0));
          return;
        }
        this.submitting.set(false);
        this.finishImport(
          res.message || `Applied ${res.applied ?? 0} labels`,
          res.missing_count ?? 0,
          res.failed_count ?? 0,
        );
      },
      error: (err) => {
        this.submitting.set(false);
        this.importError.set(apiErrorMessage(err, 'Import failed'));
      },
    });
  }

  /**
   * Track the background auto-resolve of entries whose media weren't in the
   * dataset (#2703) and report its outcome once it lands.
   *
   * The import response only describes the in-request pass; fetching and
   * embedding the missing media happens on a detector task, which publishes
   * the rest of the numbers as `ingest_result`. `appliedInRequest` is what the
   * first pass already applied, so the final line can report the total.
   */
  private awaitAutoResolve(taskId: string, appliedInRequest: number): void {
    this.ingestSub?.unsubscribe();
    this.ingestSub = this.progressEvents.detectorTaskUntilDone$(taskId).subscribe({
      next: (task) => this.ingestTask.set(task),
      complete: () => {
        const task = this.ingestTask();
        this.ingestTask.set(null);
        this.ingestSub = null;
        this.submitting.set(false);

        if (task?.error) {
          this.importError.set(`Could not resolve the missing elements: ${task.error}`);
          this.finishImport(`Applied ${appliedInRequest} label(s).`, 0, 0);
          return;
        }
        const result = (task?.ingest_result ?? {}) as IngestResult;
        const resolved = result.ingested ?? 0;
        let message = `Applied ${appliedInRequest + (result.applied ?? 0)} label(s).`;
        if (resolved > 0) {
          message += ` Auto-resolved ${resolved} missing element(s) from their sources.`;
          // The re-applied labels are new votes; refresh so they show up.
          this.imported.emit();
        }
        this.finishImport(message, result.unresolved ?? 0, result.failed ?? 0);
      },
    });
  }

  /** Render the terminal outcome and schedule the auto-close. */
  private finishImport(message: string, missingCount: number, failedCount: number): void {
    this.successMessage.set(message);
    if (missingCount > 0) {
      // Show unresolved elements as a warning but don't prompt; the
      // backend already tried to auto-resolve them.
      this.importError.set(
        `${missingCount} element(s) could not be resolved from their original sources.`,
      );
    } else if (failedCount > 0) {
      // Per-entry application failures (logical-bug-audit H31); the
      // import partially landed and the user should know which entries
      // need to be retried.
      this.importError.set(
        `${failedCount} element(s) failed to apply. The remaining labels were applied successfully.`,
      );
    }
    const hasIssue = missingCount > 0 || failedCount > 0;
    this.closeTimer = setTimeout(() => this.close(), hasIssue ? 3000 : 1500);
  }

  /** Bar geometry for the running auto-resolve ingest. */
  get ingestBar(): ProgressBarState {
    return progressBarState(this.ingestTask());
  }

  /** One-line status for the running auto-resolve ingest. */
  get ingestMessage(): string {
    return formatProgressMessage(this.ingestTask(), 'Resolving missing elements…');
  }


  triggerAddGood(): void {
    this.addGoodInput()?.nativeElement.click();
  }

  triggerAddBad(): void {
    this.addBadInput()?.nativeElement.click();
  }

  onAddToPile(event: Event, label: 'good' | 'bad'): void {
    const input = event.target as HTMLInputElement;
    if (!input.files?.length) return;
    const file = input.files[0];
    input.value = '';

    if (label === 'good') {
      this.addingGood.set(true);
    } else {
      this.addingBad.set(true);
    }
    this.importError.set('');
    this.successMessage.set('');

    this.mediasApi.addToPile(file, label).subscribe({
      next: (result) => {
        const action = result.is_new ? 'Added new media' : 'Matched existing media';
        this.successMessage.set(`${action} to ${label} pile.`);
        this.voteState.loadVotes();
        this.imported.emit();
        if (label === 'good') {
          this.addingGood.set(false);
        } else {
          this.addingBad.set(false);
        }
      },
      error: (err) => {
        this.importError.set(apiErrorMessage(err, `Failed to add media to ${label} pile`));
        if (label === 'good') {
          this.addingGood.set(false);
        } else {
          this.addingBad.set(false);
        }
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
    // The ingest itself keeps running on the server (and reports on the
    // dashboard); we just stop rendering it.
    this.ingestSub?.unsubscribe();
    this.ingestSub = null;
  }
}
