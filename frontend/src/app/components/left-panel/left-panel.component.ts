import {
  ChangeDetectionStrategy,
  Component,
  computed,
  effect,
  inject,
  input,
  OnInit,
  output,
  signal,
  untracked,
  viewChild,
} from '@angular/core';
import { rxResource } from '@angular/core/rxjs-interop';
import { CommonModule } from '@angular/common';
import { SortBarComponent } from './sort-bar/sort-bar.component';
import { SelectModeComponent } from './select-mode/select-mode.component';
import { BalanceComponent } from './balance/balance.component';
import { ProgressIndicatorsComponent } from './progress-indicators/progress-indicators.component';
import { MediaListComponent } from './media-list/media-list.component';
import { PhotoGridComponent } from './photo-grid/photo-grid.component';
import { CollapsePhotosToggleComponent } from './collapse-photos-toggle/collapse-photos-toggle.component';
import { StripeOverviewComponent } from './stripe-overview/stripe-overview.component';
import { AutopilotPanelComponent } from './autopilot-panel/autopilot-panel.component';
import { DatasetCountsComponent } from './dataset-counts/dataset-counts.component';
import { ViewControlsComponent } from '../view-controls/view-controls.component';
import { IconComponent } from '../icon/icon.component';
import { ToastyHintComponent } from '../toasty-hint/toasty-hint.component';
import { SidePanelToggleComponent } from '../side-panel-toggle/side-panel-toggle.component';
import { Media, MediaTypeInfo } from '../../models/api.models';
import type { LabelingStatusResponse } from '../../generated/api-client/models/labeling-status-response';
import { DatasetsListingsApiService } from '../../services/datasets-listings-api.service';
import { EmbedderCapabilityService } from '../../services/embedder-capability.service';
import { MediaTypeCapabilityService } from '../../services/media-type-capability.service';
import { CollapsePhotosService } from '../../services/collapse-photos.service';
import { SortMode, SelectMode, SortedItem } from '../../services/sort-state.service';
import { allItemsLabeled } from '../../utils/all-labeled';
import { DEFAULT_BETA, type LineBalance } from '../../utils/line-balance';
import type { TestLineState } from '../../utils/line-test';

export type { SortMode, SelectMode, SortedItem };

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-left-panel',
  standalone: true,
  imports: [
    CommonModule,
    SortBarComponent,
    SelectModeComponent,
    BalanceComponent,
    ProgressIndicatorsComponent,
    MediaListComponent,
    PhotoGridComponent,
    CollapsePhotosToggleComponent,
    StripeOverviewComponent,
    AutopilotPanelComponent,
    DatasetCountsComponent,
    ViewControlsComponent,
    IconComponent,
    ToastyHintComponent,
    SidePanelToggleComponent,
  ],
  templateUrl: './left-panel.component.html',
  styleUrl: './left-panel.component.scss',
})
export class LeftPanelComponent implements OnInit {
  readonly medias = input<Media[]>([]);
  readonly sortOrder = input<SortedItem[] | null>(null);
  readonly threshold = input<number | null>(null);
  /** What the balance says about `threshold` (#4247, #4413), for the list line and minimap marker. */
  readonly balance = input<LineBalance | null>(null);
  /** True when the ranking is windowed and more rows can be paged in. */
  readonly sortHasMore = input(false);
  /** True while a page fetch is in flight. */
  readonly loadingMore = input(false);
  /** The ranking's `sort_token`, which Collapse to photos groups by photo (#4751). */
  readonly sortToken = input<string | null>(null);
  /** Faces Collapse to photos leaves out: Tune's verified ones, as its list does. */
  readonly hiddenIds = input<Set<number>>(new Set());
  readonly selectedId = input<number | null>(null);
  readonly goodVotes = input<Set<number>>(new Set());
  readonly badVotes = input<Set<number>>(new Set());
  /**
   * True when the active detector (or active votes, when no detector is
   * loaded) has at least one good and one bad label.  Used to gate "Sort by
   * Learned"; distinct from ``goodVotes`` / ``badVotes`` because those Sets
   * only contain media IDs in the *currently loaded* dataset.
   */
  readonly learnedSortAvailable = input(false);
  /** Active detector's saved labelset counts (across all datasets). */
  readonly labelsetGoodCount = input(0);
  readonly labelsetBadCount = input(0);
  /** True once ``/api/votes`` has answered, so the labelset counts above are
   *  facts rather than not-yet-loaded zeroes. Forwarded to the autopilot
   *  panel, which gates its completion hand-off on the distinction. */
  readonly votesLoaded = input(false);
  readonly sortMode = input<SortMode>('text');
  readonly selectMode = input<SelectMode>('top');
  /** The active detector's balance, F-beta's beta (#4413). */
  readonly beta = input<number>(DEFAULT_BETA);
  /** How many items the line returns, for the balance control's count; null when unknown. */
  readonly returned = input<number | null>(null);
  readonly sortBusy = input(false);
  readonly sortStatus = input('');
  readonly sortProgress = input(0);
  readonly sortProgressTotal = input(0);
  readonly sortOverall = input<number | null>(null);
  readonly sortStepEnd = input<number | null>(null);
  readonly sortEtaSeconds = input<number | null>(null);
  readonly labelingStatus = input<LabelingStatusResponse | null>(null);
  readonly gridGoalWidth = input<number>(80);
  readonly focusMode = input<'click' | 'hover'>('click');
  readonly loadSortLabel = input('');
  readonly textQuery = input('');
  /**
   * The user has hidden the left panel (`hide_left_panel`, #4673). It folds
   * to its strip on the Autopilot tab only, Train's or Tune's: Manual and
   * Review are driven from the list, so they keep it. See {@link folded}.
   */
  readonly collapsed = input(false);
  readonly autopilotEnabled = input(true);
  /**
   * True when Autopilot cannot run on the active (dataset, detector) pair: the
   * dataset's embedder can't search by text, the detector has no media-example
   * seed, and there aren't yet enough labels for Learn sort. In that state
   * Autopilot has no way to seed its first sort, so the tab is disabled and the
   * panel falls back to Manual. It re-enables once Learn sort becomes available
   * (the parent flips this back to ``false`` once both label classes exist).
   */
  readonly autopilotDisabled = input(false);
  /** The detector is a received, read-only copy: the host also sets
   *  {@link autopilotDisabled}, and this says why instead of the no-seed reason. */
  readonly readOnly = input(false);
  /**
   * The server's `autopilot_only` lock (#4666): Train has no Manual tab and
   * Tune no Review tab, and neither renders its tab bar. Train stays on
   * Autopilot whatever the user's `autopilot_enabled` preference says; when
   * Autopilot has no way to seed its first sort (`autopilotDisabled`) the panel
   * says why instead of falling back to Manual.
   */
  readonly autopilotOnly = input(false);
  /** 'label' = full labeling UI (default), 'find' = the Tune view's Autopilot / Review tabs (#4524, #4525) */
  readonly panelMode = input<'label' | 'find'>('label');
  /**
   * Find's tab (#4524): `autopilot` is the Tune autopilot, whose phase panel the
   * host projects as `[findAutopilot]`; `review` is today's Find in full, the
   * ranked work queue under the line. The host owns it, since the centre and
   * right panes switch with it.
   */
  readonly findTab = input<'autopilot' | 'review'>('autopilot');
  /** Toasty's hint under the Review tab (#4807): the host says when. */
  readonly reviewHint = input(false);
  /** Find: the balance is frozen while a test phase runs (#4524). */
  readonly balanceLocked = input(false);
  /** Find: the balance control's state line, this corpus's test result or untested (#4524). */
  readonly balanceLineState = input<TestLineState | null>(null);
  /**
   * Find: what to say about the detector the pass was given, on both tabs
   * (#4643): under the label quota it is its typed query (#4758) or the Goods'
   * centroid, not a trained detector. Empty for a trained one.
   */
  readonly findDetectorNote = input('');
  /** Disable all interaction (used during Find scoring). */
  readonly disabled = input(false);
  /** Display name of the current dataset. */
  readonly datasetName = input('');

  readonly sortModeChange = output<SortMode>();
  readonly selectModeChange = output<SelectMode>();
  /** The user picked a balance (a beta). */
  readonly betaChange = output<number>();
  readonly textSort = output<string>();
  readonly learnedSort = output<void>();
  readonly loadSort = output<void>();
  readonly modelSelected = output<string>();
  readonly exampleSortStarted = output<unknown>();
  readonly mediaSelect = output<number>();
  /** Bubbles the media-list "Load More" request up to the sort owner. */
  readonly loadMore = output<void>();
  readonly mediaVote = output<{
    id: number;
    vote: 'good' | 'bad';
}>();
  readonly mediaContextRequest = output<{
    id: number;
    x: number;
    y: number;
}>();
  readonly indicatorClick = output<string>();
  /** User clicked the Cancel button on the running sort progress bar. */
  readonly sortCancel = output<void>();
  /** Find mode: browse the unverified positives as their own UMAP projection. */
  readonly browse = output<void>();
  /** Find mode: promote the unverified positives into their own dataset. */
  readonly toDataset = output<void>();
  /** Find mode: export the unverified positives (above-threshold work queue). */
  readonly unverifiedExport = output<void>();
  readonly autopilotStart = output<void>();
  readonly autopilotStop = output<void>();
  readonly autopilotRefocus = output<void>();
  /** The strip's arrow, or the ◀ at the head of the Autopilot tab: the host flips `collapsed`. */
  readonly toggleCollapse = output<void>();
  readonly autopilotEnabledChange = output<boolean>();
  /** Find: the user picked a tab (#4524). */
  readonly findTabChange = output<'autopilot' | 'review'>();

  readonly mediaListComponent = viewChild(MediaListComponent);

  /** Collapse to photos (#4751): the list shows the ranking as its photos. */
  readonly collapse = inject(CollapsePhotosService);
  /**
   * Said on Tune's work-queue actions while the ranking shows photos: they
   * still send faces, since the detector is a face detector and its labels
   * are face crops.
   */
  readonly queueFacesNote = computed(() =>
    this.collapse.active() ? ' (the faces themselves, not their photos)' : '',
  );

  readonly activeTab = signal<'manual' | 'autopilot'>('autopilot');

  /** Folded to the strip: hidden, and on an Autopilot tab (Train's own, or Tune's `findTab`). */
  readonly folded = computed(
    () =>
      this.collapsed() &&
      (this.panelMode() === 'find' ? this.findTab() : this.activeTab()) === 'autopilot',
  );

  private readonly datasetsListingsApi = inject(DatasetsListingsApiService);
  private readonly embedderCaps = inject(EmbedderCapabilityService);
  private readonly mediaTypeCaps = inject(MediaTypeCapabilityService);

  // Media-type metadata rides `rxResource`: loads once on creation (no request
  // signal = eager), wrapping the existing generated-client read so the
  // interceptor chain still applies. Embedder capability metadata comes from
  // the shared `EmbedderCapabilityService` cache instead.
  private readonly mediaTypesResource = rxResource({
    stream: () => this.datasetsListingsApi.getMediaTypes(),
  });
  // Read behind `hasValue()`: `value()` throws once the read fails (#5661), and
  // the grid header falls back to the capitalized media type without it.
  private readonly mediaTypeInfos = computed<MediaTypeInfo[]>(() =>
    this.mediaTypesResource.hasValue() ? this.mediaTypesResource.value().media_types : [],
  );

  /**
   * Media-type label shown in the grid header, derived from the current grid
   * contents.  Tracks both the medias and the media-type metadata so the
   * header never lags behind the grid: it resets to ``'Media'`` when the grid
   * empties, and upgrades from the capitalized fallback to the proper display
   * name once the metadata finishes loading (which can arrive *after* the
   * first batch of medias).
   */
  readonly mediaTypeName = computed(() => {
    const medias = this.medias();
    const typeId = medias.length > 0 ? medias[0].media_type : '';
    if (!typeId) return 'Media';
    const info = this.mediaTypeInfos().find((mt) => mt.type_id === typeId);
    return info?.name ?? typeId.charAt(0).toUpperCase() + typeId.slice(1);
  });

  /**
   * Labels in the active detector's labelset, across every dataset, for the
   * Train header's counts (#5772); ``null`` until ``/api/votes`` has answered,
   * since the counts are zeroed defaults before then, not facts.
   */
  readonly labelsetCount = computed(() =>
    this.votesLoaded() ? this.labelsetGoodCount() + this.labelsetBadCount() : null,
  );

  /**
   * Every item in the grid below carries a label, so the list has nothing left
   * to offer. Drives the header chip — the grid itself still shows every item
   * (with its vote badge), so without a word in the header "there is nothing
   * left to pick" and "the thing I am looking for is further down" look the
   * same (#4028).
   *
   * Label mode only: under Find the list is a work queue measured by
   * *verified*, not by good/bad, so the same two sets would read as a
   * different fact.
   */
  readonly allLabeled = computed(
    () => this.panelMode() === 'label'
      && allItemsLabeled(this.medias(), this.goodVotes(), this.badVotes()),
  );

  /**
   * What the Manual grid says when its ranking is empty (#4157). In Manual
   * every sort ranks the whole dataset, so an empty ranking over a non-empty
   * dataset means no sort has run yet — the pair reset writes ``[]`` — not
   * that the dataset is empty. Point the user at the sort bar rather than
   * implying there is nothing to label.
   */
  readonly manualEmptyRankingNote = computed(() =>
    this.sortBusy() ? 'Sorting…' : 'Choose a sort order above to see your items.',
  );

  /**
   * Whether the active dataset's embedder can embed text queries.  If the
   * embedder is unknown (e.g. embedders haven't loaded yet, or the media
   * doesn't carry an embedder field), default to ``true`` so we never hide a
   * working feature.  ``supportsTextAny`` reads the capability signal, so this
   * recomputes when the registry loads.
   */
  readonly textSortAvailable = computed(() => {
    const medias = this.medias();
    const first = medias.length > 0 ? medias[0] : null;
    const names = first?.embedders ?? (first?.embedder ? [first.embedder] : []);
    return this.embedderCaps.supportsTextAny(names);
  });

  /** Previous ``autopilotDisabled`` value; ``null`` until the effect's first run. */
  private prevAutopilotDisabled: boolean | null = null;

  constructor() {
    effect(() => {
      const disabled = this.autopilotDisabled();
      untracked(() => {
        const first = this.prevAutopilotDisabled === null;
        this.prevAutopilotDisabled = disabled;
        if (first) return;
        // Autopilot just became impossible (e.g. medias loaded and revealed a
        // no-text embedder, after we optimistically started on entry). Fall
        // back to Manual so the user can label by hand; the doomed text sort is
        // also skipped upstream. When it flips back to available we leave the
        // user where they are and just re-enable the tab.
        //
        // Under the Autopilot-only lock there is no Manual to fall back to:
        // stop, stay on the tab (which says why), and start again once a seed
        // exists.
        if (this.panelMode() !== 'label' || this.activeTab() !== 'autopilot') return;
        if (disabled) {
          if (!this.autopilotOnly()) this.activeTab.set('manual');
          this.autopilotStop.emit();
        } else if (this.autopilotOnly()) {
          this.autopilotStart.emit();
        }
      });
    });

    // The lock can land after `ngOnInit` (settings still loading on a deep
    // link into Train), with the panel already on Manual: move to Autopilot.
    effect(() => {
      if (!this.autopilotOnly()) return;
      untracked(() => {
        if (this.panelMode() !== 'label' || this.activeTab() !== 'manual') return;
        this.activeTab.set('autopilot');
        if (!this.autopilotDisabled()) this.autopilotStart.emit();
      });
    });
  }

  ngOnInit(): void {
    this.embedderCaps.ensureLoaded();
    this.mediaTypeCaps.ensureLoaded();
    if (this.panelMode() === 'find') {
      // Find mode doesn't use tabs; keep manual as a no-op default
      this.activeTab.set('manual');
    } else {
      const onAutopilot = this.autopilotOnly() || (this.autopilotEnabled() && !this.autopilotDisabled());
      this.activeTab.set(onAutopilot ? 'autopilot' : 'manual');
      if (onAutopilot && !this.autopilotDisabled()) {
        this.autopilotStart.emit();
      }
    }
  }

  /**
   * Count of unverified positives: items above the cutoff in the work-queue
   * ranking. In Find mode ``sortOrder`` is the *unverified* ranking (verified
   * items are filtered out upstream), so the above-threshold slice is exactly
   * the unverified positives. Gates the Find work-queue action buttons —
   * Browse / To Dataset / Export all operate on exactly this set.
   */
  /** Why the work queue's Browse / To Dataset / Export buttons are disabled,
   *  or ``''`` while they are not: a disabled button always says why (#5533). */
  get queueActionsBlocker(): string {
    if (this.disabled()) return 'Wait for the current run to finish';
    return this.unverifiedGoodCount === 0 ? 'No unreviewed likely matches left' : '';
  }

  get unverifiedGoodCount(): number {
    const order = this.sortOrder();
    const threshold = this.threshold();
    if (!order || threshold == null) return 0;
    const cutoff = threshold;
    let n = 0;
    for (const item of order) {
      if (item.score >= cutoff) n++;
    }
    return n;
  }

  onStripeClick(index: number): void {
    this.mediaListComponent()?.scrollToIndex(index);
  }

  setTab(tab: 'manual' | 'autopilot'): void {
    // Autopilot can't be entered while it has no way to seed a first sort.
    if (tab === 'autopilot' && this.autopilotDisabled()) return;
    // Nor can Manual be under the Autopilot-only lock (#4666).
    if (tab === 'manual' && this.autopilotOnly()) return;
    if (tab === this.activeTab()) {
      if (tab === 'autopilot') {
        this.autopilotRefocus.emit();
      }
      return;
    }
    const previous = this.activeTab();
    this.activeTab.set(tab);
    if (previous === 'autopilot') {
      this.autopilotStop.emit();
    }
    if (tab === 'autopilot') {
      this.autopilotStart.emit();
    }
    this.autopilotEnabledChange.emit(tab === 'autopilot');
  }
}
