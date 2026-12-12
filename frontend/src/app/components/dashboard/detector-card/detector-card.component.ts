import { ChangeDetectionStrategy, Component, DestroyRef, ElementRef, HostListener, effect, inject, input, output, signal, viewChild } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { LoadingTask } from '../../../models/api.models';
import { JobProgressComponent } from '../../job-progress/job-progress.component';
import {
  ProgressBarState,
  ProgressHeader,
  formatProgressHeader,
  progressBarState,
} from '../../../utils/format-progress';
import { formatTimestamp } from '../../../utils/format-date';
import { ContextMenuComponent, ContextMenuItem } from '../../context-menu/context-menu.component';
import { IconComponent } from '../../icon/icon.component';
import { buildDetectorCardMenuItems, CARD_MENU_MIN_WIDTH, overflowMenuItems } from '../card-context-menu-items';
import { DashboardLoadingTasksService } from '../../../services/dashboard-loading-tasks.service';
import { MediaTypeCapabilityService } from '../../../services/media-type-capability.service';
import { DetectorsSharingApiService } from '../../../services/detectors-sharing-api.service';
import type { LineTestVerdict } from '../../../generated/api-client/models/line-test-verdict';
import { verdictLine, verdictTitle } from '../../../utils/line-test';
import {
  hasForeignModifications,
  isLinked,
  isSharedOwned,
  receivedTitle,
  sharedTitle,
  sharingNote,
  sharingSyncError,
} from '../../../utils/detector-sharing';

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'tr[vt-detector-card]',
  standalone: true,
  host: {
    class: 'entity-card',
    '[class.selected]': 'selected()',
    '[class.dimmed]': 'dimmed()',
    '[class.loading-error]': 'hasLoadingError',
  },
  imports: [CommonModule, FormsModule, JobProgressComponent, ContextMenuComponent, IconComponent],
  templateUrl: './detector-card.component.html',
  styleUrl: './detector-card.component.scss',
})
export class DetectorCardComponent {
  private readonly loadingTasksSvc = inject(DashboardLoadingTasksService);
  private readonly mediaTypeCaps = inject(MediaTypeCapabilityService);
  private readonly sharingApi = inject(DetectorsSharingApiService);
  private readonly destroyRef = inject(DestroyRef);

  readonly detector = input<any>(undefined);
  readonly currentUser = input('');
  readonly isDefaultLogin = input(true);
  readonly columnOrder = input<string[]>([]);
  readonly selected = input(false);
  readonly dimmed = input(false);
  readonly loadingTask = input<LoadingTask | undefined>(undefined);
  /** Detector sharing is on for this deployment: the menu offers Share… and
   *  Fork on a detector of the user's own (`DetectorMenuSharing`). */
  readonly sharingEnabled = input(false);

  /** True while this row's delete-confirm dialog is open (driven by the
   *  dashboard's `deletingDetectorId`). Spins the trash icon to 90° while open;
   *  the reverse animation plays back to 0° once the dialog resolves. */
  readonly deleting = input(false);
  wasDeleting = false;
  private previousDeleting = false;

  get hasLoadingError(): boolean {
    return !!this.loadingTask()?.error;
  }

  constructor() {
    effect(() => {
      const value = this.deleting();
      if (value && !this.previousDeleting) this.wasDeleting = true;
      this.previousDeleting = value;
    });
  }

  readonly rowClick = output<MouseEvent>();

  @HostListener('click', ['$event'])
  onClick(event: MouseEvent): void {
    this.rowClick.emit(event);
  }

  @HostListener('contextmenu', ['$event'])
  onContextMenu(event: MouseEvent): void {
    // While renaming, let the native menu serve the text input (paste, etc.).
    if (this.editing) return;
    // A loading/errored row shows a progress bar in place of the actions, so
    // there is nothing to act on.
    if (this.loadingTask()) return;
    event.preventDefault();
    // Right-click gets the complete action list; the ⋯ button gets the overflow
    // subset (see openMenuAt).
    this.openMenuAt(event.clientX, event.clientY, false);
  }
  readonly rename = output<string>();
  readonly delete = output<void>();
  readonly export = output<void>();
  readonly addLabels = output<void>();
  /** Not `load`: an `(event)` binding on a component's host also adds a native
   *  DOM listener of that name, so outputs here never take a DOM event's name
   *  (an `unload` one made Chromium log a policy violation, #5740). */
  readonly loadDetector = output<void>();
  readonly browse = output<void>();
  readonly stats = output<void>();
  readonly cancelTask = output<string>();
  readonly dismissTask = output<string>();
  readonly checkboxToggle = output<void>();
  readonly security = output<void>();
  /** Opens the Auto-export dialog: where this detector's labels sync to. */
  readonly autoExport = output<void>();
  /** Emits the new AutoFind membership: true for "Move to AutoFind", false for
   *  "Move to Drafts". */
  readonly setAutofind = output<boolean>();
  /** "Share…" (and the "Remote sync failed" link): who this detector is shared with. */
  readonly share = output<void>();
  /** "Check for updates" on a received detector: fetch the owner's latest. */
  readonly checkUpdates = output<void>();
  /** "Fork": a copy of the user's own, with provenance. */
  readonly fork = output<void>();

  /** True for an AutoFind detector (``autofind``): the row is frozen, so the
   *  editing affordances (rename pencil, inline Delete) are hidden and the
   *  menu omits the editing verbs — Move to Drafts first to edit. */
  get frozen(): boolean {
    return !!this.detector()?.autofind;
  }

  /** True for a received, read-only copy (`sync_mode: linked`): its name and
   *  labels change only through Check for updates, so the rename pencil is
   *  hidden and the menu offers Fork instead of the editing verbs. Its inline
   *  Delete stays, and removes the local copy only. */
  get linked(): boolean {
    return isLinked(this.detector());
  }

  /** No rename pencil: an AutoFind detector, or a received one. */
  get nameLocked(): boolean {
    return this.frozen || this.linked;
  }

  /** True for a detector of the user's own bound to a shared container. */
  get sharedOwned(): boolean {
    return isSharedOwned(this.detector());
  }

  /** Why this row's container is not in use here, or `''` (the listing's `sharing_note`). */
  get sharingNote(): string {
    return sharingNote(this.detector());
  }

  /** Who a shared detector reaches, read from its container on the badge's
   *  first hover (the listing does not carry it); `null` until then. */
  private readonly audience = signal<{ recipients: number | null; isPublic: boolean } | null>(null);
  private audienceAsked = false;

  /** The badge's title: who, when, and what the last check found. */
  get sharingBadgeTitle(): string {
    const d = this.detector();
    if (this.linked) return receivedTitle(d);
    const audience = this.audience();
    return sharedTitle(d, audience?.recipients ?? null, audience?.isPublic ?? false);
  }

  /** Ask the container who it is shared with, once per row, for the Shared badge's title. */
  onSharedBadgeHover(): void {
    if (this.audienceAsked || !this.sharedOwned || this.sharingNote) return;
    this.audienceAsked = true;
    this.sharingApi
      .getSharingView(this.detector().id)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (view) =>
          this.audience.set({
            recipients: Array.isArray(view.recipients) ? view.recipients.length : null,
            isPublic: view.public === true,
          }),
        // No audience line is better than a wrong one; the next hover asks again.
        error: () => (this.audienceAsked = false),
      });
  }

  /** The badge turns amber when something about the container is off: a note
   *  (local-only here), or a received container someone else has written to. */
  get sharingBadgeWarns(): boolean {
    if (this.sharingNote) return true;
    return this.linked && hasForeignModifications(this.detector());
  }

  /** The last owner push's failure, shown as the "Remote sync failed" link. */
  get syncError(): string {
    return sharingSyncError(this.detector());
  }

  get syncErrorTitle(): string {
    return this.isOwner
      ? `The last save to the shared copy failed: ${this.syncError}. Click to open Share…`
      : `The last save to the shared copy failed: ${this.syncError}`;
  }

  onSyncError(event: MouseEvent): void {
    event.stopPropagation();
    if (this.isOwner) this.share.emit();
  }

  /** The inline trash button's title: a received copy's delete leaves the owner's alone. */
  get deleteTitle(): string {
    return this.linked ? "Delete your local copy (the owner's detector is unaffected)" : 'Delete detector';
  }

  /** The newest test verdict an AutoFind detector keeps (#4526), which its row
   *  shows under the name; null for one never tested (and for a draft, whose
   *  listing leaves it out). */
  get verdict(): LineTestVerdict | null {
    return this.detector()?.test_verdict ?? null;
  }

  get verdictText(): string {
    const verdict = this.verdict;
    if (!verdict) return 'Untested';
    return `${verdict.stale ? '⚠ Out of date · ' : ''}Tested on ${verdictLine(verdict)}`;
  }

  get verdictHint(): string {
    const verdict = this.verdict;
    if (!verdict) {
      return 'No test has measured what this detector ships. Tick it and a dataset it never trained on, then click Tune.';
    }
    return verdictTitle(verdict);
  }

  /** The labelset-source field values this detector still lacks (#4913): its
   *  labels are not auto-exported until they are filled in. Empty when it
   *  syncs nowhere or has everything it needs. */
  get autoExportMissing(): string[] {
    return this.detector()?.labelset_source_status?.missing_fields ?? [];
  }

  get autoExportWarning(): string {
    const status = this.detector()?.labelset_source_status;
    const target = status?.display_name || 'its sync target';
    return this.isOwner
      ? `This detector's labels are not auto-exported to ${target} yet: click to fill in ${this.autoExportMissing.join(', ')}`
      : `This detector's labels are not auto-exported to ${target} yet; its creator needs to fill in ${this.autoExportMissing.join(', ')}`;
  }

  onAutoExportWarning(event: MouseEvent): void {
    event.stopPropagation();
    if (this.isOwner) this.autoExport.emit();
  }

  /** True for a just-created detector that has never been trained (no labels
   *  yet). Drives the "Empty" hint so a fresh detector reads as new rather than
   *  broken. */
  get isUntrained(): boolean {
    return (this.detector()?.num_training ?? 0) === 0;
  }

  /** True when the current user created this detector (only the creator may
   *  rename/delete it or edit its access list). */
  get isOwner(): boolean {
    return this.detector()?.created_by === this.currentUser();
  }

  readonly renameInput = viewChild<ElementRef<HTMLInputElement>>('renameInput');

  editing = false;
  wasEditing = false;
  editName = '';

  contextMenuOpen = false;
  contextMenuX = 0;
  contextMenuY = 0;
  contextMenuItems: ContextMenuItem[] = [];

  startRename(event: MouseEvent): void {
    event.stopPropagation();
    this.beginRename();
  }

  /** Enter inline-rename mode (shared by the pencil button and the menu). */
  beginRename(): void {
    this.editing = true;
    this.wasEditing = true;
    this.editName = this.detector().name;
    setTimeout(() => this.renameInput()?.nativeElement.focus());
  }

  /** Open the shared action menu at a viewport point.
   *  ``buildDetectorCardMenuItems`` is the single source of truth for the action
   *  list; ``overflow`` trims the verbs already shown as inline icons (Load,
   *  Browse, Delete) so the ⋯ button reads as "more" while right-click stays
   *  complete. */
  private openMenuAt(x: number, y: number, overflow: boolean): void {
    const items = buildDetectorCardMenuItems(
      this.detector(),
      { isDefaultLogin: this.isDefaultLogin(), isOwner: this.isOwner },
      { enabled: this.sharingEnabled() },
    );
    this.contextMenuItems = overflow ? overflowMenuItems(items) : items;
    this.contextMenuX = x;
    this.contextMenuY = y;
    this.contextMenuOpen = true;
  }

  /** Open the overflow action menu from the ⋯ button, right-aligned under it so
   *  the menu never spills off the viewport's right edge. */
  onOverflow(event: MouseEvent): void {
    event.stopPropagation();
    const rect = (event.currentTarget as HTMLElement).getBoundingClientRect();
    this.openMenuAt(Math.max(8, rect.right - CARD_MENU_MIN_WIDTH), rect.bottom + 4, true);
  }

  onContextMenuAction(id: string): void {
    this.contextMenuOpen = false;
    switch (id) {
      case 'load':
        this.loadDetector.emit();
        break;
      case 'browse':
        this.browse.emit();
        break;
      case 'security':
        this.security.emit();
        break;
      case 'rename':
        this.beginRename();
        break;
      case 'add-labels':
        this.addLabels.emit();
        break;
      case 'export':
        this.export.emit();
        break;
      case 'stats':
        this.stats.emit();
        break;
      case 'auto-export':
        this.autoExport.emit();
        break;
      case 'share':
        this.share.emit();
        break;
      case 'check-updates':
        this.checkUpdates.emit();
        break;
      case 'fork':
        this.fork.emit();
        break;
      case 'move-to-autofind':
        this.setAutofind.emit(true);
        break;
      case 'move-to-drafts':
        this.setAutofind.emit(false);
        break;
      case 'delete':
        this.delete.emit();
        break;
    }
  }

  dismissContextMenu(): void {
    this.contextMenuOpen = false;
  }

  confirmRename(): void {
    const trimmed = this.editName.trim();
    if (trimmed && trimmed !== this.detector().name) {
      this.rename.emit(trimmed);
    }
    this.editing = false;
  }

  cancelRename(): void {
    this.editing = false;
  }

  onPencilAnimationEnd(): void {
    if (!this.editing) {
      this.wasEditing = false;
    }
  }

  onDeleteAnimationEnd(): void {
    if (!this.deleting()) {
      this.wasDeleting = false;
    }
  }

  onRenameKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter') {
      this.confirmRename();
    } else if (event.key === 'Escape') {
      this.cancelRename();
    }
  }

  onLoad(event: MouseEvent): void {
    event.stopPropagation();
    this.loadDetector.emit();
  }

  onDelete(event: MouseEvent): void {
    event.stopPropagation();
    this.delete.emit();
  }

  onCheckboxClick(event: MouseEvent): void {
    event.stopPropagation();
    this.checkboxToggle.emit();
  }

  formatDate(timestamp: number | null): string {
    return formatTimestamp(timestamp);
  }

  /** The Age-Off cell: when this detector's cached label vectors age off,
   *  "Never" for a cache stamped while the server had no age-off, and "—"
   *  while nothing is cached (the next Load embeds the labels). */
  get ageOffLabel(): string {
    const detector = this.detector();
    if (!detector?.vectors_cached) return '—';
    return detector.vectors_expires_at != null ? this.formatDate(detector.vectors_expires_at) : 'Never';
  }

  /** The Type cell's icon, as the media-type registry serves it (the
   *  dashboard loads it), so every type gets one, not a hardcoded few (#5178). */
  get typeIcon(): string {
    return this.mediaTypeCaps.iconFor(this.detector()?.media_type);
  }

  capitalizeType(type: string | undefined): string {
    if (!type) return '-';
    return type.charAt(0).toUpperCase() + type.slice(1);
  }

  // `vt-job-progress` stops the click before it reaches the row, so no event.
  onCancelTask(): void {
    const task = this.loadingTask();
    if (task) {
      this.cancelTask.emit(task.task_id);
    }
  }

  onDismissTask(event: MouseEvent): void {
    event.stopPropagation();
    const task = this.loadingTask();
    if (task) {
      this.dismissTask.emit(task.task_id);
    }
  }

  taskBar(): ProgressBarState {
    const t = this.loadingTask();
    if (!t) return { value: 0, max: 1, indeterminate: true };
    return progressBarState(t);
  }

  get taskProgressInfo(): ProgressHeader {
    const task = this.loadingTask();
    if (!task) return { header: '', subtitle: '', detail: '', eta: '' };
    return formatProgressHeader(task, 'detector', task.embedder);
  }

  /** True once Cancel has been clicked on this row's task and the backend is
   *  still unwinding it; swaps the Cancel button for a "Cancelling…" badge. */
  get taskCancelling(): boolean {
    const task = this.loadingTask();
    return !!task && this.loadingTasksSvc.isCancelling(task.task_id);
  }
}
