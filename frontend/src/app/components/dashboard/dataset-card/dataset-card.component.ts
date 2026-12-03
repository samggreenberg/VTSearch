import { ChangeDetectionStrategy, Component, ElementRef, HostListener, LOCALE_ID, computed, effect, inject, input, output, viewChild } from '@angular/core';
import { CommonModule, formatNumber } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { LoadingTask } from '../../../models/api.models';
import { JobProgressComponent } from '../../job-progress/job-progress.component';
import {
  ProgressBarState,
  ProgressHeader,
  ProgressKind,
  formatProgressHeader,
  progressBarState,
} from '../../../utils/format-progress';
import { formatTimestamp } from '../../../utils/format-date';
import { ContextMenuComponent, ContextMenuItem } from '../../context-menu/context-menu.component';
import { IconComponent } from '../../icon/icon.component';
import { buildDatasetCardMenuItems, CARD_MENU_MIN_WIDTH, overflowMenuItems } from '../card-context-menu-items';
import { DashboardLoadingTasksService } from '../../../services/dashboard-loading-tasks.service';
import { MediaTypeCapabilityService } from '../../../services/media-type-capability.service';

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'tr[vt-dataset-card]',
  standalone: true,
  host: {
    class: 'entity-card',
    '[class.selected]': 'selected()',
    '[class.dimmed]': 'dimmed()',
    '[class.loading-error]': 'hasLoadingError',
  },
  imports: [CommonModule, FormsModule, JobProgressComponent, ContextMenuComponent, IconComponent],
  templateUrl: './dataset-card.component.html',
  styleUrl: './dataset-card.component.scss',
})
export class DatasetCardComponent {
  private readonly loadingTasksSvc = inject(DashboardLoadingTasksService);
  private readonly mediaTypeCaps = inject(MediaTypeCapabilityService);
  private readonly locale = inject(LOCALE_ID);

  readonly dataset = input<any>(undefined);
  readonly currentUser = input('');
  readonly isDefaultLogin = input(true);
  readonly columnOrder = input<string[]>([]);
  readonly selected = input(false);
  readonly dimmed = input(false);
  readonly loadingTask = input<LoadingTask | undefined>(undefined);
  /** How many of the user's AutoFind detectors are for this dataset's media
   *  type; enables the menu's "Run AutoFind" when non-zero. */
  readonly autofindDetectorCount = input(0);
  /** Names of the other datasets this one's multi-dataset import produced
   *  (#4747); undefined when it has none left. Named in the name's tooltip. */
  readonly importSiblings = input<readonly string[] | undefined>(undefined);

  /** True while this row's delete-confirm dialog is open (driven by the
   *  dashboard's `deletingDatasetId`). Spins the trash icon to 90° while open;
   *  the reverse animation plays back to 0° once the dialog resolves. */
  readonly deleting = input(false);
  wasDeleting = false;
  private previousDeleting = false;
  /** Which progress vocabulary to render the inline row with. ``projection``
   *  is used while the Browse button pre-builds the dataset's projection. */
  readonly taskKind = input<ProgressKind>('dataset');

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
  readonly stats = output<void>();
  readonly delete = output<void>();
  /** Not `load`: an `(event)` binding on a component's host also adds a native
   *  DOM listener of that name (#5740). */
  readonly loadDataset = output<void>();
  readonly browse = output<void>();
  /** The People item (a Face dataset's only): open its people (#5590). */
  readonly people = output<void>();
  readonly autofind = output<void>();
  readonly security = output<void>();
  readonly cancelTask = output<string>();
  readonly dismissTask = output<string>();
  readonly checkboxToggle = output<void>();

  get isOwner(): boolean {
    return this.dataset()?.created_by === this.currentUser();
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
    this.editName = this.dataset().name;
    setTimeout(() => this.renameInput()?.nativeElement.focus());
  }

  /** Open the shared action menu at a viewport point.
   *  ``buildDatasetCardMenuItems`` is the single source of truth for the action
   *  list; ``overflow`` trims the verbs already shown as inline icons (Load,
   *  Browse, Delete) so the ⋯ button reads as "more" while right-click stays
   *  complete. */
  private openMenuAt(x: number, y: number, overflow: boolean): void {
    const items = buildDatasetCardMenuItems(
      this.dataset(),
      { isDefaultLogin: this.isDefaultLogin(), isOwner: this.isOwner },
      this.autofindDetectorCount(),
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
        this.loadDataset.emit();
        break;
      case 'browse':
        this.browse.emit();
        break;
      case 'people':
        this.people.emit();
        break;
      case 'autofind':
        this.autofind.emit();
        break;
      case 'security':
        this.security.emit();
        break;
      case 'rename':
        this.beginRename();
        break;
      case 'stats':
        this.stats.emit();
        break;
      case 'delete':
        this.delete.emit();
        break;
    }
  }

  dismissContextMenu(): void {
    this.contextMenuOpen = false;
  }

  /** Tooltip on the Items count, which goes red once the import dropped some
   *  (#5732). Which ones, and why, are in the Stats window. */
  readonly droppedTitle = computed(() => {
    const n = this.dataset()?.num_items;
    const count = n == null ? 'Some items dropped.' : `${formatNumber(n, this.locale)} ${n === 1 ? 'item' : 'items'}. Some dropped.`;
    return `${count} Check Stats for more detail.`;
  });

  confirmRename(): void {
    const trimmed = this.editName.trim();
    if (trimmed && trimmed !== this.dataset().name) {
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
    this.loadDataset.emit();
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

  /** Tooltip for the name: which datasets came from the same import, or none
   *  when the dataset has no siblings. The name already ends in its kind of
   *  media and the Type column shows it too, so the name carries no badge (#5461).
   *  Several siblings are a bulleted list, one per line, not a comma-joined
   *  row of long names (#5532). */
  get importSiblingsTitle(): string | null {
    const siblings = this.importSiblings() ?? [];
    if (siblings.length === 0) return null;
    if (siblings.length === 1) return `Imported together with ${siblings[0]}`;
    return ['Imported together with:', ...siblings.map((name) => `• ${name}`)].join('\n');
  }

  /** The Type cell's icon, as the media-type registry serves it (the
   *  dashboard loads it), so every type gets one, not a hardcoded few (#5178). */
  get typeIcon(): string {
    return this.mediaTypeCaps.iconFor(this.dataset()?.media_type);
  }

  capitalizeType(type: string | undefined): string {
    if (!type) return '-';
    return type.charAt(0).toUpperCase() + type.slice(1);
  }

  /** A projection build or a people fit keeps the actions column beside its
   *  bar, with its own icon waggling there; a load takes the whole row. */
  get keepsActions(): boolean {
    const kind = this.taskKind();
    return kind === 'projection' || kind === 'people';
  }

  /** The vocabulary the inline row speaks: a background AutoFind or Find on
   *  this dataset is not a load, whatever `taskKind` says. */
  get effectiveTaskKind(): ProgressKind {
    const run = this.loadingTask()?.autofind;
    if (!run) return this.taskKind();
    return run.trigger === 'find' ? 'find' : 'autofind';
  }

  get taskProgressInfo(): ProgressHeader {
    const task = this.loadingTask();
    if (!task) return { header: '', subtitle: '', detail: '', eta: '' };
    return formatProgressHeader(task, this.effectiveTaskKind, task.embedder);
  }

  get taskBar(): ProgressBarState {
    const task = this.loadingTask();
    if (!task) return { value: 0, max: 1, indeterminate: true };
    return progressBarState(task);
  }

  /** True once Cancel has been clicked on this row's task and the backend is
   *  still unwinding it; swaps the Cancel button for a "Cancelling…" badge. */
  get taskCancelling(): boolean {
    const task = this.loadingTask();
    return !!task && this.loadingTasksSvc.isCancelling(task.task_id);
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
}
