import { AfterViewInit, ChangeDetectionStrategy, Component, computed, DestroyRef, effect, ElementRef, inject, OnDestroy, OnInit, signal, untracked, viewChild } from '@angular/core';
import { takeUntilDestroyed, toSignal } from '@angular/core/rxjs-interop';

import { Subscription, combineLatest, filter, map, pairwise, switchMap, take } from 'rxjs';
import { LeftPanelComponent } from '../left-panel/left-panel.component';
import { CenterPanelComponent } from '../center-panel/center-panel.component';
import type { VoteHintId } from '../center-panel/voting-overlay/voting-overlay.component';
import type { StrayLabel, StrayLabelVote } from '../center-panel/stray-label/stray-label.component';
import type { DetectorLabelView } from '../../generated/api-client/models/detector-label-view';
import { MediaTypeCapabilityService } from '../../services/media-type-capability.service';
import { labelFallbackIcon, withRegionParam } from '../../utils/label-tile';
import type { NavDirection } from '../../services/keyboard.service';
import { RightPanelComponent } from '../right-panel/right-panel.component';
import {
  ContextMenuComponent,
  ContextMenuItem,
} from '../context-menu/context-menu.component';
import {
  MediaCropModalComponent,
  MediaCropResult,
} from '../modals/media-crop-modal/media-crop-modal.component';
import { NewThingFlowsService } from '../../services/new-thing-flows.service';
import { ToastService } from '../../services/toast.service';
import { SortingApiService } from '../../services/sorting-api.service';
import { PairRecoveryService } from '../../services/pair-recovery.service';
import { PairScopeService } from '../../services/pair-scope.service';
import { SortRunnerService } from '../../services/sort-runner.service';
import { adaptivePoll } from '../../services/adaptive-poll';
import { DetectorsLabelsApiService } from '../../services/detectors-labels-api.service';
import { DetectorsFindApiService } from '../../services/detectors-find-api.service';
import { DetectorsRegistryApiService } from '../../services/detectors-registry-api.service';
import { LabelSessionService } from '../../services/label-session.service';
import { MediaStateService } from '../../services/media-state.service';
import { VoteStateService } from '../../services/vote-state.service';
import { VoteHistoryService } from '../../services/vote-history.service';
import { LabelsetStateService } from '../../services/labelset-state.service';
import { SortStateService, SortMode, SelectMode } from '../../services/sort-state.service';
import { SettingsStateService } from '../../services/settings-state.service';
import { PanelHideStateService, type PanelSide } from '../../services/panel-hide-state.service';
import { AutopilotStateService, cappedInOpening, type AutopilotPhase } from '../../services/autopilot-state.service';
import { EmbedderCapabilityService } from '../../services/embedder-capability.service';
import { ActiveContextService } from '../../services/active-context.service';
import { SourcePhotoService } from '../../services/source-photo.service';
import { ActiveDetectorService } from '../../services/active-detector.service';
import { ContextSwitchService } from '../../services/context-switch.service';
import { DatasetStateService } from '../../services/dataset-state.service';
import { DetectorSharingFlowsService } from '../../services/detector-sharing-flows.service';
import { READ_ONLY_HINT } from '../../utils/detector-sharing';
import { DetectorRegistryEntry } from '../../generated/api-client/models/detector-registry-entry';
import { ProgressModalComponent, ProgressMetric } from '../modals/progress-modal/progress-modal.component';
import { ResortPromptModalComponent, ResortResult } from '../modals/resort-prompt-modal/resort-prompt-modal.component';
import { SpotCheckRunnerService } from './spot-check-runner.service';
import type { LabelingStatusResponse } from '../../generated/api-client/models/labeling-status-response';
import { snapPanelWidthToGridColumns, iconSizeToGoalWidth } from '../../utils/grid-icon-size';
import { PanelResizeDirective } from '../../directives/panel-resize.directive';
import { SidePanelToggleComponent } from '../side-panel-toggle/side-panel-toggle.component';
import { ToastyHintComponent } from '../toasty-hint/toasty-hint.component';
import {
  MediaPrefetchService,
  PREFETCH_DEPTH,
  imageUrlsWhileImages,
} from '../../services/media-prefetch.service';
import { LabelViewPanelStateService } from './label-view-panel-state.service';
import { buildMediaContextMenuItems } from './media-context-menu-items';

/** What armed a {@link LabelViewComponent.seedRankingIfUnranked} run. */
type SeedTrigger = 'entry' | 'pair' | 'retrain';

/** Autopilot's opening phases, on the text or example sort: no detector is trained there (#4496). */
const AUTOPILOT_OPENING: ReadonlySet<AutopilotPhase> = new Set<AutopilotPhase>(['idle', 'good', 'bad', 'more']);

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-label-view',
  standalone: true,
  imports: [
    LeftPanelComponent,
    CenterPanelComponent,
    RightPanelComponent,
    ProgressModalComponent,
    ResortPromptModalComponent,
    ContextMenuComponent,
    MediaCropModalComponent,
    PanelResizeDirective,
    SidePanelToggleComponent,
    ToastyHintComponent,
  ],
  providers: [LabelViewPanelStateService, PairScopeService, SortRunnerService, SpotCheckRunnerService],
  templateUrl: './label-view.component.html',
  styleUrl: './label-view.component.scss',
})
export class LabelViewComponent implements OnInit, AfterViewInit, OnDestroy {
  private sortingApi = inject(SortingApiService);
  private detectorsLabelsApi = inject(DetectorsLabelsApiService);
  private detectorsFindApi = inject(DetectorsFindApiService);
  private detectorsRegistryApi = inject(DetectorsRegistryApiService);
  private labelSession = inject(LabelSessionService);
  mediaState = inject(MediaStateService);
  voteState = inject(VoteStateService);
  private voteHistory = inject(VoteHistoryService);
  private labelsetState = inject(LabelsetStateService);
  private mediaTypeCaps = inject(MediaTypeCapabilityService);
  sortState = inject(SortStateService);
  private settingsState = inject(SettingsStateService);
  /** Public: the template hands the left panel `panelHide.left()`. */
  readonly panelHide = inject(PanelHideStateService);
  private autopilotStateService = inject(AutopilotStateService);
  private embedderCaps = inject(EmbedderCapabilityService);
  private activeContext = inject(ActiveContextService);
  private pairRecovery = inject(PairRecoveryService);
  private newThingFlows = inject(NewThingFlowsService);
  private sourcePhoto = inject(SourcePhotoService);
  private toast = inject(ToastService);
  private activeDetector = inject(ActiveDetectorService);
  private contextSwitch = inject(ContextSwitchService);
  private datasetState = inject(DatasetStateService);
  private sharingFlows = inject(DetectorSharingFlowsService);
  panelState = inject(LabelViewPanelStateService);
  /** Component-provided. Public: the header binds `pairScope.datasetName()`. */
  readonly pairScope = inject(PairScopeService);
  /** Component-provided sort orchestration (#3428): the sorts, and the
   *  `autoSelectNext` each one ends on. Private — the template's surface is the
   *  one-line handlers below, which forward to it. */
  private readonly sortRunner = inject(SortRunnerService);
  /** Component-provided: Autopilot's Spot Check step, whose picks the advance shows while it runs (#5136). */
  private readonly spotRun = inject(SpotCheckRunnerService);
  private readonly mediaPrefetch = inject(MediaPrefetchService);

  readonly layoutRef = viewChild.required<ElementRef<HTMLElement>>('layout');
  readonly centerPanel = viewChild(CenterPanelComponent);
  private readonly leftPanel = viewChild(LeftPanelComponent);

  /** Name of the trainable model owning the labels shown on the right pane.
   *  Empty when no trainable model is active; the right pane then falls
   *  back to cid-based vote display. */
  readonly trainableModelName = signal<string | null>(null);
  /** Registry id of {@link trainableModelName}'s detector: what the
   *  registry routes key on. Null whenever the name is. */
  private trainableModelId: string | null = null;

  /**
   * The stored label on screen in the centre whose item is not in this
   * dataset (#5769), by its labelset element id; null while the centre shows
   * the selected item. Picked from the Labels pile, and dropped by any pick of
   * an item, any change of the selection, ↓ / ↑, or a pair switch.
   */
  private readonly strayLabelId = signal<string | null>(null);

  /** Every stored label of the detector, as the Labels pile has them. */
  private readonly labelsetElements = toSignal(
    combineLatest([this.labelsetState.good$, this.labelsetState.bad$]).pipe(map(([good, bad]) => [...good, ...bad])),
    { initialValue: [] as DetectorLabelView[] },
  );

  /**
   * {@link strayLabelId} as the centre shows it, read from the live labelset,
   * so a flip shows at once and a removal takes the label off screen, back to
   * the selected item. Null too once the label resolves into the dataset, where
   * the item itself is the thing to show. Compared by value: the labelset poll
   * hands over the same label as a new object every few seconds.
   */
  readonly strayLabel = computed<StrayLabel | null>(
    () => {
      const id = this.strayLabelId();
      if (id === null) return null;
      const elem = this.labelsetElements().find((e) => e.id === id);
      if (!elem || (elem.cid !== null && elem.cid !== undefined)) return null;
      const model = this.trainableModelName();
      const thumbnailUrl =
        model && this.mediaTypeCaps.usesThumbnails(elem.media_type)
          ? withRegionParam(this.detectorsLabelsApi.labelThumbnailUrl(model, elem.id), elem.region_box)
          : '';
      return {
        id: elem.id,
        name: elem.name || elem.filename || elem.origin_name,
        label: elem.label,
        thumbnailUrl,
        isAudio: elem.media_type === 'audio',
        fallbackIcon: labelFallbackIcon(elem.media_type),
        blurred: elem.blurred ?? false,
      };
    },
    {
      equal: (a, b) =>
        a === b ||
        (a !== null &&
          b !== null &&
          a.id === b.id &&
          a.name === b.name &&
          a.label === b.label &&
          a.thumbnailUrl === b.thumbnailUrl &&
          a.isAudio === b.isAudio &&
          a.fallbackIcon === b.fallbackIcon &&
          a.blurred === b.blurred),
    },
  );
  /**
   * The active detector is a received, read-only copy: the centre's Good / Bad
   * are disabled with a Fork, a vote from the grids or the Labels panel is
   * refused with the same offer, and Autopilot (which only asks for votes)
   * stays off. The server's 409 `detector_read_only` is the backstop.
   */
  readonly readOnly = this.activeDetector.readOnly;
  readonly labelingStatus = signal<LabelingStatusResponse | null>(null);
  /** Each side's open width: what the divider set, kept while the side is folded. */
  readonly leftWidth = signal(260);
  readonly rightWidth = signal(300);
  /**
   * Folded to its strip (#4673). The left folds on the Autopilot tab only (the
   * left panel decides, as it owns the tab); the right on every tab.
   */
  readonly leftCollapsed = computed(() => this.leftPanel()?.folded() ?? false);
  readonly rightCollapsed = this.panelHide.right;
  /** The width each side takes in the grid: its strip's while folded. */
  readonly leftExtent = computed(() => (this.leftCollapsed() ? this.COLLAPSED_WIDTH : this.leftWidth()));
  readonly rightExtent = computed(() => (this.rightCollapsed() ? this.COLLAPSED_WIDTH : this.rightWidth()));
  readonly autopilotEnabled = signal(true);
  /** The server's Autopilot-only lock (#4666): Train shows no Manual tab. */
  readonly autopilotOnly = computed(() => this.settingsState.settingsSignal()?.autopilot_only === true);
  /** True when autopilot has reached its terminal "exhausted" state — every
   *  item in a tiny dataset is labeled but the indicators never went green.
   *  Drives the center-pane "nothing left to label" message so the pane is
   *  never left blank with a stale item stuck in the metadata strip. */
  readonly autopilotExhausted = signal(false);
  /** True while a windowed-sort "Load More" page fetch is in flight. Aliased
   *  from the runner that owns it, so the template binding is unchanged. */
  readonly loadingMoreSort = this.sortRunner.loadingMoreSort;
  /** True when the manual (non-Autopilot) advance has nothing left to move to:
   *  every row in the loaded ranking is labeled. Bound into the centre panel so
   *  the last vote in a dataset lands on a message rather than on the blank
   *  pane the vote-swipe animation otherwise leaves behind (#3887). Aliased
   *  from {@link SortRunnerService}, which owns the advance rule. */
  readonly queueExhausted = this.sortRunner.queueExhausted;
  /** True when every item in the *dataset* is labeled, sort or no sort. Aliased
   *  from {@link SortRunnerService}; see its doc for the two paths that reach
   *  it without {@link queueExhausted} ever being true (#4028). */
  readonly datasetExhausted = this.sortRunner.datasetExhausted;
  /** True while the advance is a server round-trip still in the air (the `new`
   *  Select mode, or the Spot Check step dealing its next round). Bound into the
   *  centre panel so the voted item stays swiped off-screen until its successor
   *  arrives, rather than sliding back into view for the length of the wait
   *  (#4307). */
  readonly advancePending = computed(() => this.sortRunner.advancePending() || this.spotRun.advancePending());

  /**
   * The centre pane has nothing left to show and should say so, for any of the
   * four reasons below. They are one input because the pane renders one
   * message; they are kept apart in {@link exhaustedHeading} /
   * {@link exhaustedDetail} because the way out differs — a finished ranking
   * has "load more", a finished dataset has only undo and export, and
   * Autopilot's stop at Done has the Dashboard and Manual. Never while the Spot
   * Check step runs: its picks are the next items, whatever the ranking's
   * window holds (#5136).
   */
  readonly centreExhausted = computed(
    () => (this.autopilotDoneStop() || this.autopilotExhausted() || this.datasetExhausted() || this.queueExhausted())
      && !this.viewingPick()
      && this.spotCheck() === null,
  );

  /** Autopilot's run state as a signal, for the hint below. */
  private readonly autopilotRun = toSignal(this.autopilotStateService.state$, { requireSync: true });

  /**
   * Autopilot has reached Done and stops there (#5774): the centre pane says
   * the detector is trained in place of a next item, and the vote buttons and
   * keys go inert. Done used to be a step on the panel and a hint under the
   * Dashboard button that the next vote cleared, so a user clicking at speed
   * voted on through it and was never told to stop. Labeling on is Manual's
   * job, a click away on the pane.
   *
   * Every run that reaches Done stops, the one that trained the detector or a
   * later one on a detector already trained. Done stays done (#4621): the stop
   * holds until the run ends (Manual, or leaving the view) or votes are undone
   * back into Autopilot's opening. Picking an item from a list still shows it,
   * so a vote can be changed ({@link viewingPick}); undo works too.
   */
  readonly autopilotDoneStop = computed(() => {
    const run = this.autopilotRun();
    return run.phase !== 'idle' && run.doneReached;
  });

  /** The Done stop offers Manual, unless the Autopilot-only lock has none or nothing is left to label. */
  readonly manualOffered = computed(
    () => this.autopilotDoneStop() && !this.autopilotOnly() && !this.wholeDatasetDone(),
  );

  /**
   * Toasty's one hint on the Train view's panes (#4680, #4807), or `null`.
   * While Autopilot runs with an item on screen: `revote` on an item the user
   * picked that is already labeled (#4824), on any run; otherwise
   * `start-voting` on a detector that has no labels and nothing voted yet, or
   * on the run that trains the detector before its first vote (the first vote
   * ends it), then, on that run (as the hand-off, see
   * `AutopilotStateService.startedUntrained`), `fix-votes` for
   * the run's first vote and one hint per phase after it, until the run
   * reaches Done, when the hand-off under the Dashboard button takes over.
   * Every step has one, Spot Check's included (#5538): its picks are just the
   * next items (#5136), so its hint, like the others, says to keep clicking.
   * Nothing shows while that hand-off is up.
   */
  private readonly trainHint = computed<VoteHintId | 'fix-votes' | null>(() => {
    const run = this.autopilotRun();
    if (run.phase === 'idle' || this.autopilotStateService.handoff()) return null;
    const votes = this.voteState;
    const selected = this.mediaState.selectedMedia;
    if (!votes.votesLoaded || selected === null) return null;
    // The label it was picked with, still on it: a vote on the item moves the
    // label before its swipe ends, and the hint must not name the new one.
    // Autopilot's current step is the way back, so not with nothing left to pick.
    const picked = this.pickedLabel();
    if (
      this.viewingPick() &&
      picked !== null &&
      this.labelOf(selected.id) === picked &&
      !(this.autopilotDoneStop() || this.autopilotExhausted() || this.datasetExhausted() || this.queueExhausted())
    ) {
      return 'revote';
    }
    if (this.centreExhausted()) return null;
    // The two vote tallies move at different times: the item's own state as
    // the click lands, the labelset's counts after a round-trip.
    const labelsetTotal = votes.labelsetGoodCount + votes.labelsetBadCount;
    const votedHere = votes.goodVotes.size + votes.badVotes.size;
    if (Math.max(labelsetTotal, votedHere) === 0) return 'start-voting';
    if (!this.autopilotStateService.startedUntrained() || run.doneReached) return null;
    // Counted from where the run began: a detector made from a media example
    // holds it as a Good, which is not a vote the user cast here (#5229).
    const cast = this.autopilotStateService.runVotes(labelsetTotal, votedHere);
    if (cast <= 0) return 'start-voting';
    if (cast === 1) return 'fix-votes';
    switch (run.phase) {
      case 'good':
        return 'find-goods';
      case 'bad':
        return 'find-bads';
      case 'more':
        return 'find-more';
      case 'hard':
      case 'new':
        return 'keep-voting';
      case 'spot':
        return 'spot-check';
      default:
        return null;
    }
  });

  /** The hint over the Good / Bad buttons: {@link trainHint}, unless that stands beside Labels. */
  readonly voteHint = computed<VoteHintId | null>(() => {
    const hint = this.trainHint();
    return hint === 'fix-votes' ? null : hint;
  });

  /** `fix-votes`, beside the Labels panel: where the run's first vote went, and how to change one. */
  readonly labelsHint = computed(() => this.trainHint() === 'fix-votes');

  /**
   * The item the user picked by hand while the "nothing left" pane was up, or
   * `null`.
   *
   * The pane replaces the viewer, so without this it swallows every click in
   * the grid and in the vote piles — and the pane's own message sends the user
   * to those piles to review their labels. Picking something is an explicit
   * "show me this one", so it wins over a message about the queue.
   *
   * Stored as the id rather than as a flag so it expires on its own: a pair
   * change clears the selection, which no longer matches, and the pane comes
   * back for the new pair without anything having to reset it. A vote clears it
   * outright — that is the user going back to labelling, where the message is
   * the point again.
   */
  private readonly pickedWhileDone = signal<number | null>(null);

  /** The label the item picked by hand had when it was picked, or `null` when
   *  it had none: what `revote` names (#4824). */
  private readonly pickedLabel = signal<'good' | 'bad' | null>(null);

  /** The label the Good / Bad buttons show for item `id`. */
  private labelOf(id: number): 'good' | 'bad' | null {
    if (this.voteState.effectiveGood(id)) return 'good';
    return this.voteState.effectiveBad(id) ? 'bad' : null;
  }

  /** True while the selection is still the item {@link pickedWhileDone}
   *  recorded. Both being `null` is not a match: that is "nothing picked and
   *  nothing selected", which is the state a fresh entry is in. */
  private readonly viewingPick = computed(() => {
    const picked = this.pickedWhileDone();
    return picked !== null && this.mediaState.selectedId() === picked;
  });

  /** Whether the dataset is finished (no more items anywhere) or merely the
   *  loaded ranking is. Autopilot reaching `exhausted` means the former: its
   *  own terminal state is "every item in this dataset is labeled". */
  private readonly wholeDatasetDone = computed(
    () => this.autopilotExhausted() || this.datasetExhausted(),
  );

  readonly exhaustedHeading = computed(() => {
    if (this.autopilotDoneStop()) return 'Your detector is trained';
    return this.wholeDatasetDone() ? 'Nothing left to label' : 'Nothing left in this ranking';
  });

  readonly exhaustedDetail = computed(() => {
    // Autopilot's stop at Done (#5774). What said Done is on the panel's Done
    // step; here, only where to go next.
    if (this.autopilotDoneStop()) {
      if (this.wholeDatasetDone()) {
        return 'Autopilot has finished, and every item in this dataset is labeled. '
          + 'Go to the Dashboard to put your detector to work.';
      }
      return this.manualOffered()
        ? 'Autopilot has finished. Go to the Dashboard to put your detector to work, '
          + 'or switch to Manual to keep labeling this dataset yourself.'
        : 'Autopilot has finished. Go to the Dashboard to put your detector to work.';
    }
    // Deliberately one sentence for both halves of `wholeDatasetDone`. The
    // pane used to credit Autopilot by name here, but `autopilotExhausted`
    // tracks the phase machine whether or not Autopilot is the thing the user
    // is running — so a hand-labeled dataset was told Autopilot had labeled it.
    // "Every item is labeled" is true either way and costs nothing.
    if (this.wholeDatasetDone()) {
      return 'Every item in this dataset is labeled. Review your labels in the side panels, '
        + 'export them, or press Cmd/Ctrl-Z to undo the last one.';
    }
    return 'Every item in the current ranking is labeled. Load more results, change the sort, '
      + 'or pick an item from the list on the left.';
  });
  progressModalMetric: ProgressMetric | null = null;

  // SortStateService / VoteStateService are now signal-backed (their value
  // getters read private signals), so the template binds those getters directly
  // — `sortState.sortBusy`, `voteState.goodVotes`, … — and they repaint under
  // zoneless when the state changes from async callbacks. The per-consumer
  // `toSignal` bridges this component used to carry are gone (Phase 2.5).

  // Per-media-type panel preferences (grid size, focus mode, saved widths) live
  // on `panelState`; the template reads getters on it directly.
  get gridGoalWidthLeft(): number { return this.panelState.gridGoalWidthLeft; }
  get focusModeLeft(): 'click' | 'hover' { return this.panelState.focusModeLeft; }
  get focusModeRight(): 'click' | 'hover' { return this.panelState.focusModeRight; }

  /** Autopilot's Spot Check step running, by why it runs; null while none does. Its picks are the advance's while it runs. */
  readonly spotCheck = computed(() => this.autopilotRun().spotCheck);
  /**
   * A check just closed and the line is being re-read. Until it lands the
   * balance on hand is the one from before the check, whose `done_check_due`
   * predates it: read now, it would start the check before Done straight
   * after a check that has just measured the line.
   */
  private readonly awaitingLine = signal(false);

  // Re-sort prompt state
  // Signals, as the prompt is: the vote that raises it, and Autopilot's start
  // that resets the tally, both arrive in async callbacks.
  readonly showResortPrompt = signal(false);
  readonly resortCurrentType = signal<'text' | 'media'>('text');
  readonly resortCurrentDisplay = signal('');
  /** Labels cast, and how many of them were positive, since the current
   *  example sort began (Autopilot start or the last swapped-in example).
   *  Unlike `resortVoteCount`, these survive a "keep": the prompt reports the
   *  whole run of the sort it is asking about. */
  readonly resortSortClicks = signal(0);
  readonly resortSortPositives = signal(0);
  private resortInterval = 10;
  private resortVoteCount = 0;
  private resortNextThreshold = 0;
  /** The prompt has come up for the click cap this run (#4903): once, whatever the user answers. */
  private resortCapShown = false;

  /** A folded side's strip, in px; the `.layout--*-collapsed` rules in the SCSS match it. */
  readonly COLLAPSED_WIDTH = 48;

  // --- Auto-pop after an icon-size change ---
  // Resizing the divider pops the panel tight to the grid columns on release.
  // Changing icon size reflows the grid but leaves the panel at its old snapped
  // width, so a gap remains. We re-pop tight once the user has *settled* on a
  // size: a debounce coalesces a flurry of size bumps ("up, up, no — down") into
  // a single pop, instead of lunging narrower on every click.
  /** ms of no icon-size changes before a settled panel auto-pops tight. */
  private readonly AUTO_POP_DELAY = 700;
  /** Class-removal timeout for the animated pop; ≥ the SCSS transition so it
   *  always completes before live dragging goes instant again. */
  private readonly AUTO_POP_ANIM_MS = 220;
  private leftPopTimer: ReturnType<typeof setTimeout> | null = null;
  private rightPopTimer: ReturnType<typeof setTimeout> | null = null;
  private animatePopTimer: ReturnType<typeof setTimeout> | null = null;
  /** Last grid goal width observed per side, used to detect icon-size changes.
   *  Null until a baseline is captured for the active media type. */
  private lastGoalWidthLeft: number | null = null;
  private lastGoalWidthRight: number | null = null;
  /** Media type the goal-width baselines above belong to. A change here means a
   *  media-type switch (not a user resize), so we re-baseline without popping. */
  private autoPopMediaType = '';
  readonly LEFT_MIN = 180;
  readonly RIGHT_MIN = 150;
  readonly CENTER_MIN = 100;
  readonly DIVIDER_TOTAL = 16; // 2 × 8px dividers
  private readonly destroyRef = inject(DestroyRef);
  // NOTE: a subscription started from `modelId$` (which emits *before*
  // `pair$`) must stay on component teardown — `takeUntilDestroyed` — rather
  // than the pair scope, or `reloadForNewPair`'s teardown would kill the
  // request it just issued for the new pair.
  private statusPolling$: Subscription | null = null;
  /** Armed by `ngOnInit` (`'entry'`) and `reloadForNewPair` (`'pair'`),
   *  consumed once the pair's votes land: the backstop that ranks the pair
   *  when nothing else did. See {@link seedRankingIfUnranked}. */
  private pendingSeed: SeedTrigger | null = null;
  /** Live {@link scheduleSeedRanking} timer, so a later switch (or the view
   *  closing) supersedes the seed an earlier one armed. */
  private seedTimer: ReturnType<typeof setTimeout> | null = null;
  /** What armed the live {@link seedTimer}. */
  private seedTrigger: SeedTrigger = 'pair';
  /** How long a scheduled seed waits. Long enough for an Autopilot phase change
   *  riding the same vote load to fire its own sort first — the seed then sees
   *  that ranking and stands down, instead of both training the same model. */
  private readonly SEED_DELAY_MS = 300;
  private autopilotTextSortPending = false;
  private autopilotMediaSortPending = false;
  /** `autoSelect` for whichever of the two pending seed sorts above is armed:
   *  a seeded re-rank defers its selection to the centre effect below, and
   *  the deferral must survive the wait for medias. */
  private pendingSeedAutoSelect = true;
  /** Armed on entry and on each pair reload; consumed once medias first render
   *  to snap both panels tight to the grid (see ``snapPanelsOnLoad``). */
  private pendingSnapOnLoad = false;
  /** A left-panel snap found no grid to measure, and is still owed: the
   *  Autopilot tab has none, and it is the tab a fresh app opens on (#4347).
   *  Paid when the grid next mounts (see the left-grid effect in the
   *  constructor); cleared by any snap that lands. */
  private leftSnapOwed = false;
  /** True from entry, and from each pair reload, until the user acts on the
   *  centre: the item on screen is then the view's pick, not the user's, and
   *  every ranking that lands for the pair re-picks it. See the effect in the
   *  constructor. */
  private centreProvisional = false;

  constructor() {
    // #4736: the runner asks the view whether this run holds its typed query.
    this.sortRunner.holdsTypedQuery = () => this.autopilotHoldsTypedQuery;

    this.followForks();

    // #4496: Autopilot checks when the server says one is due. The balance
    // lands with each learned sort, and the check waits for the sort to settle.
    // Under the typed query's hold it is the held learned ranking's (#4736):
    // the hold changes what is shown, not what Autopilot asks.
    effect(() => {
      const due = this.sortRunner.askBalance?.checkDue ?? false;
      if (!due || this.sortState.sortBusy) return;
      untracked(() => this.runDueCheck());
    });
    // The check before Done: the phase machine reaches `spot` once every light
    // is green, and the step runs unless the server says a check ended moments
    // ago, or the line has none to run (`done_check_due`). Read once the sort
    // has settled, so the balance is this line's. Not past Done, which stops
    // Autopilot (#5774): a run that reached Done with every item labeled, then
    // had one undone, comes back here unchecked, and goes on to Done unchecked.
    effect(() => {
      const run = this.autopilotRun();
      if (run.phase !== 'spot' || run.spotCheck !== null || this.sortState.sortBusy || this.awaitingLine()) return;
      const due = (this.sortRunner.askBalance?.doneCheckDue ?? false) && !run.doneReached;
      untracked(() => {
        if (due) this.autopilotStateService.beginSpotCheck('done');
        else this.autopilotStateService.skipDoneCheck();
      });
    });
    // The Spot Check step draws its first picks as it begins, and the item on
    // screen stays: the next advance shows the first pick (#5136). The step
    // going off under a running check (Autopilot stopped) cancels it.
    effect(() => {
      const on = this.spotCheck() !== null;
      untracked(() => (on ? this.spotRun.start() : this.spotRun.cancel()));
    });
    this.spotRun.ended = (_finished, owed) => this.onSpotCheckEnded(owed);
    // Warm the next review image while the reviewer is looking at this one
    // (#3896). The fetch used to be issued only once the vote POST had come
    // back, so its ~300 ms client gap, its transfer and its decode were all
    // paid with somebody waiting; think time is ~600 ms-2 s of idle network.
    //
    // Keyed off the *selection*, not the vote, so the warm starts as soon as an
    // item is on screen — and the next PREFETCH_DEPTH items, not just one.
    //
    // The peek reads the ranking, the votes, the select mode and the cut as
    // well, so the effect re-runs whenever the prediction can change with the
    // same item still on screen: most often a learned re-sort landing after the
    // previous vote, which reorders the queue the warm was computed from. The
    // prefetch then aborts the stale picks and fetches the new ones. A
    // prediction that is still wrong at vote time costs one unused fetch, never
    // a wrong image: a warm only fills the HTTP cache entry for its own URL.
    //
    // While the Spot Check step runs, the next items are its picks.
    effect(() => {
      const id = this.mediaState.selectedId();
      const upcoming = this.spotCheck() !== null
        ? this.spotRun.upcoming(id, PREFETCH_DEPTH)
        : this.sortRunner.peekUpcomingMedia(id, PREFETCH_DEPTH);
      untracked(() => this.warmUpcomingImages(id, upcoming));
    });
    this.destroyRef.onDestroy(() => this.mediaPrefetch.clear());

    // A stray label (#5769) stands in for the selected item only until the
    // selection moves: whatever moved it (an undo, a re-rank's auto-select)
    // put an item on screen to be looked at.
    effect(() => {
      this.mediaState.selectedId();
      untracked(() => this.strayLabelId.set(null));
    });

    effect(() => {
      const settings = this.settingsState.settingsSignal();
      if (!settings) return;
      // Settings is the only intended dependency. The body reads and writes the
      // panel-width signals (directly and via `applyPanelPx`); without
      // `untracked` those reads would make the effect depend on signals it also
      // writes — an infinite loop.
      untracked(() => {
        // `panelState` reads the settings signal directly (its prefs are
        // `computed`s), so there is nothing to hydrate here — this branch only
        // reacts to the new values.
        if (this.panelState.currentMediaType) {
          this.applyPanelPx();
          // Detect an icon-size change (same media type) and debounce a re-pop.
          // Skipped when the media type just switched: the media effect owns
          // re-baselining in that case (a switch must never auto-pop).
          if (this.panelState.currentMediaType === this.autoPopMediaType) {
            this.maybeScheduleAutoPop('left', this.panelState.gridGoalWidthLeft);
            this.maybeScheduleAutoPop('right', this.currentRightGoalWidth());
          }
        }
        if (settings.autopilot_enabled != null) {
          this.autopilotEnabled.set(settings.autopilot_enabled);
        }
        if (settings.autopilot_resort_interval != null) {
          this.resortInterval = settings.autopilot_resort_interval;
          // Initialize the threshold if not yet set
          if (this.resortNextThreshold === 0) {
            this.resortNextThreshold = this.resortInterval;
          }
        }
      });
    });

    effect(() => {
      const medias = this.mediaState.mediasSignal();
      // Track the embedder registry too, so the text-support check inside
      // `triggerAutopilotTextSort` is reliable (and we never fire a doomed text
      // sort on a no-text dataset); reading `infos()` here makes this effect
      // re-run once the registry resolves. Everything else runs `untracked` so
      // `applyPanelPx`'s width-signal reads/writes don't loop the effect.
      const infos = this.embedderCaps.infos();
      untracked(() => {
        if (medias.length > 0) {
          const newType = medias[0].media_type;
          if (newType !== this.panelState.currentMediaType) {
            this.panelState.setMediaType(newType);
            this.applyPanelPx();
            // Re-baseline the auto-pop tracking for the new media type so the
            // legitimate goal-width change a switch carries doesn't pop, and the
            // first real size change afterward does.
            this.captureAutoPopBaseline();
          }
          // First content of a fresh entry/reload just rendered: snap both
          // panels tight to the grid so the restored width doesn't leave a gap.
          if (this.pendingSnapOnLoad) {
            this.pendingSnapOnLoad = false;
            this.snapPanelsOnLoad();
          }
        }
        if (this.autopilotTextSortPending && medias.length > 0 && infos !== null) {
          this.autopilotTextSortPending = false;
          if (this.autopilotSeedWanted) this.triggerAutopilotTextSort(this.pendingSeedAutoSelect);
        }
        if (this.autopilotMediaSortPending && medias.length > 0) {
          this.autopilotMediaSortPending = false;
          if (this.autopilotSeedWanted) this.triggerAutopilotMediaSort(this.pendingSeedAutoSelect);
        }
      });
    });

    // Pay a left-panel snap that found no grid, once the grid mounts. Only the
    // Manual tab has one, and Autopilot is on by default, so a fresh app's first
    // Train view opens with nothing for the on-load snap to measure: it gave up,
    // and the first Manual grid showed the restored width's gap (#4347).
    effect(() => {
      const grid = this.leftPanel()?.mediaListComponent();
      untracked(() => {
        if (grid && this.leftSnapOwed && this.snapLoadFrames.left === null) {
          this.snapWhenGridReady('left');
        }
      });
    });

    // Snap the right panel tight when it opens: folded, it had no grid for the
    // on-load snap to measure (#4673).
    let rightWasFolded = this.rightCollapsed();
    effect(() => {
      const folded = this.rightCollapsed();
      untracked(() => {
        if (rightWasFolded && !folded && this.snapLoadFrames.right === null) {
          this.snapWhenGridReady('right');
        }
        rightWasFolded = folded;
      });
    });

    // Place the centre viewer's item on entry and after a pair switch, and keep
    // placing it until the user acts on it.
    //
    // The pair change clears the selection, because a media id from the pair we
    // left means nothing under the new one (`PairScopeService.clearPairState`,
    // #3489). Something has to put an item back, and every re-rank a switch
    // fires passes `autoSelect: false` — correctly, since those same calls also
    // run underneath a user who is mid-labelling, where moving them off the item
    // they are looking at is the bug. So the pick is armed by the entry or the
    // pair change itself ({@link centreProvisional}) and made here.
    //
    // It is made again for every ranking, Select mode and cut that lands while
    // the user has not acted — not only for the first ranking. Entry fires
    // several sorts whose order varies from visit to visit (Autopilot's seed,
    // its phase change onto the learned sort, `seedRankingIfUnranked`), and the
    // Select mode moves with the phase, so the first ranking in is whichever won
    // a race rather than the one the view settles on (#4318). It waits for the
    // pair's votes, too: until they land every item reads as unlabeled, and the
    // pick can be one the user labeled long ago. Once the user clicks, votes or
    // steps, the centre is theirs and no re-rank moves it (#4092).
    //
    // Deliberately silent when no ranking ever arrives: switching to a pair
    // nothing can rank — no labelset for learned sort, no Autopilot to seed a
    // text sort — leaves the centre on its placeholder, which is exactly where
    // a fresh entry to that same pair leaves it.
    effect(() => {
      const order = this.sortState.sortOrder;
      const votesLoaded = this.voteState.votesLoaded;
      // Tracked but not read below: either one moves the pick over the same
      // ranking. The vote sets are left out on purpose: the vote poll replaces
      // them every tick, and a New-mode pick is a server round trip.
      void this.sortState.selectMode;
      void this.sortState.acqThreshold;
      untracked(() => {
        if (!this.centreProvisional || !votesLoaded) return;
        if (!order || order.length === 0) return;
        this.advance();
      });
    });

    // Rank the new pair once its votes land (#3510). `votesLoaded` is the
    // trigger rather than the labelset counts: the reset flips it false and the
    // reload flips it back, whereas the counts are per-*detector* and so come
    // back identical on a dataset-only switch. It is also the moment the counts
    // stop being zeroed defaults and become facts about the pair on screen,
    // which is what `seedRankingIfUnranked` has to read. The body runs `untracked`
    // so reading the rest of the vote state here can't loop the effect.
    effect(() => {
      const votesLoaded = this.voteState.votesLoaded;
      untracked(() => {
        if (!this.pendingSeed || !votesLoaded) return;
        const trigger = this.pendingSeed;
        this.pendingSeed = null;
        this.scheduleSeedRanking(trigger);
      });
    });
  }

  ngOnInit(): void {
    this.autopilotStateService.clear();
    this.embedderCaps.ensureLoaded();
    // Train and Find share the singleton sort/vote state, so a Dashboard entry
    // still holds the previous session's ranking — media ids of a pair that may
    // not be this one. Drop it, as a pair switch does; the sort *controls* stay,
    // and the seed below re-runs them against this pair (#4092).
    this.pairScope.clearPairState();
    this.pendingSeed = 'entry';
    this.centreProvisional = true;
    this.layoutRef().nativeElement.style.setProperty('--left-width', `${this.leftWidth()}px`);
    this.layoutRef().nativeElement.style.setProperty('--right-width', `${this.rightWidth()}px`);
    this.pendingSnapOnLoad = true;
    this.mediaState.loadMedias();
    this.loadTrainingVotes();
    // Stopped in `ngOnDestroy`. The view's, not the right panel's: that one
    // unmounts while it is folded (#4673).
    this.voteState.startPolling();
    this.loadSettings();
    this.startStatusPolling();
    this.pairScope.loadDatasetName();

    this.activeContext.modelId$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((modelId) => this.refreshTrainableModelName(modelId));
    this.refreshTrainableModelName(this.activeContext.modelId);
    this.pairScope.seedBeta();

    // Reload data when the active pair changes via the top-bar switcher.
    // Skip the first emission; `ngOnInit` above already triggered the
    // initial loads.
    let firstPair = true;
    this.activeContext.pair$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe(() => {
        if (firstPair) {
          firstPair = false;
          return;
        }
        this.reloadForNewPair();
      });
    // The backend lost the pair and it has been loaded again (#5155): what the
    // backend held for this session went with it, so start over as above.
    this.pairRecovery.reloaded$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe(() => this.reloadForNewPair());

    this.autopilotStateService.state$
      .pipe(pairwise(), takeUntilDestroyed(this.destroyRef))
      .subscribe(([prev, curr]) => {
        // Autopilot's retrain mode is settled *after* activation, from the run's
        // first real reading of the labelset (#3535) — so this flip means "the
        // detector was already trained" arriving late, and the ranking has to
        // follow it even though the phase did not move. Scheduled rather than
        // fired: the same vote load usually moves the phase as well, and that
        // branch below sorts on its own.
        if (!prev.retrainMode && curr.retrainMode) this.scheduleSeedRanking('retrain');
        // A document dataset's stop rule arrives with its first labeling status,
        // which can land after the walk began on the seed sort (#4488).
        if (!prev.dryRunStop && curr.dryRunStop && prev.phase === 'more' && curr.phase === 'more') {
          this.sortState.setSortMode('learned');
          this.sortRunner.onLearnedSort(false);
        }
        if (prev.phase === curr.phase) return;
        this.autopilotExhausted.set(curr.phase === 'exhausted');
        // Into the Spot Check step, nothing moves: the check deals its own
        // picks over the ranking it fixed. Out of it, the step underneath takes
        // its Select back with no re-sort: the next ordinary vote retrains and
        // moves the list, as after any check (`onMediaVoted`).
        if (curr.phase === 'spot') return;
        if (prev.phase === 'spot') {
          if (curr.phase === 'hard') this.sortState.setSelectMode('hard');
          else if (curr.phase === 'new' || curr.phase === 'done') this.sortState.setSelectMode('new');
          return;
        }
        // Stopped: the hold ends, and the screen follows the Sort
        // `onAutopilotStop` has just set (#4736).
        if (curr.phase === 'idle') this.sortRunner.endQueryHold();
        // 'more' (#4282) resumes the Good phase's draw: the top of the seed sort
        // the Bad phase left on screen. On a document dataset it walks the
        // detector's own ranking instead, which is where its dry run was measured
        // as the stop (#4488).
        if (curr.phase === 'good' || curr.phase === 'more') {
          this.sortState.setSelectMode('top');
          if (curr.retrainMode || (curr.phase === 'more' && curr.dryRunStop)) {
            this.sortState.setSortMode('learned');
            this.sortRunner.onLearnedSort(false);
          }
        }
        else if (curr.phase === 'bad') {
          this.sortState.setSelectMode('hard');
          if (curr.retrainMode) {
            this.sortState.setSortMode('learned');
            this.sortRunner.onLearnedSort(false);
          }
        }
        else if (curr.phase === 'hard') {
          this.sortState.setSelectMode('hard');
          // Back from New under the typed query's hold, the text sort is still
          // on screen; the learned sort's result decides the mode (#4736).
          if (!this.sortRunner.queryHeld) this.sortState.setSortMode('learned');
          this.sortRunner.onLearnedSort(false);
        }
        else if (curr.phase === 'new') this.sortState.setSelectMode('new');
      });
  }

  ngAfterViewInit(): void {
    // Not once the view is gone: `centerPanel()` still returns the destroyed
    // panel, and its `init` would start the shortcuts with nothing left to
    // stop them (#5117).
    const timer = setTimeout(() => this.centerPanel()?.init());
    this.destroyRef.onDestroy(() => clearTimeout(timer));
  }

  /** Triggered by the top-bar context switcher whenever the active
   *  (dataset, detector) pair changes. Resets the view-local ephemeral
   *  state (sort results, votes cache) and re-runs the same loads that
   *  ngOnInit fires on first entry.
   *
   *  Re-ranking the new pair is {@link seedRankingIfUnranked}'s job, armed here
   *  and run once the reloaded votes land. */
  private reloadForNewPair(): void {
    // Labels are per detector and "not in the dataset" per pair.
    this.strayLabelId.set(null);
    // Supersede → quiesce → clear → reload, in that order and enforced there;
    // see `PairScopeService.resetForNewPair`.
    this.pairScope.resetForNewPair(() => {
      // Train's scoring and learned-sort subscriptions carry no `finalize`, so
      // the busy flag, the job id and the progress feed they own are reset here
      // — after the supersede, so nothing can re-set them.
      this.sortRunner.quiesce();
      this.cancelSeedRanking();
      // Read by the votes effect when the reload below lands.
      this.pendingSeed = 'pair';
      // Read by the medias effect when the reload below lands.
      this.pendingSnapOnLoad = true;
      // Read by the centre effect as the new pair's rankings land.
      this.centreProvisional = true;
      // The check's requests went with the old pair; a step still on draws a
      // fresh one at the next advance.
      this.spotRun.reset();
    });
    this.loadTrainingVotes();
  }

  /**
   * Rank the pair on screen, if nothing else has.
   *
   * Three callers, one rule. A **fresh entry** drops the previous session's
   * ranking but keeps its sort controls (#4092). A **pair switch** re-runs none
   * of what entry does — it only reloads medias and votes — so the pair it
   * lands on can end up with an empty ranking, an empty work queue and a
   * placeholder in the centre (#3510). And Autopilot's **retrain mode** only
   * becomes true once the labelset stops being a zeroed default, which is after
   * its activation sort has already gone out on the text hint (#3535); the
   * ranking has to follow the correction.
   *
   * This is deliberately a **backstop**, not a competing trigger: a re-rank
   * that an Autopilot phase change fires off the same vote load gets there
   * first (hence {@link SEED_DELAY_MS}), and this then stands down.
   *
   * **With Autopilot running**, Autopilot owns the sort. On entry its own
   * activation already fired the seed sort, so there is nothing to add. After a
   * switch or a retrain flip, it stands down on a ranking the *model itself*
   * produced or is producing. It does not stand down on a text or example
   * ranking, whether landed or still in flight: that is exactly what a late
   * retrain correction has to replace (#4326). Otherwise it picks what Autopilot
   * would: learned when the detector has both label classes, else its text /
   * example seed sort. What is left for it is what the phase machinery cannot
   * cover, because that only ever sorts on a phase *change*: a pair whose phase
   * is the one we left it in, or which never transitions at all.
   *
   * Which kind of sort that is comes from
   * {@link SortRunnerService.newestSortKind}, not from `sortMode`: a `learned`
   * mode carried over from the last session survives entry while Autopilot's
   * seed is a text sort. Standing down on a learned sort already in flight also
   * keeps a second, identical one off the server, whose job manager would park
   * it as pending and train the model again.
   *
   * **With Autopilot off**, the user's sort carries over and is re-run on this
   * pair — see {@link SortRunnerService.rerunCarriedSort} for the rule, and for
   * what falls back to Text when the new pair can't run it (#4092). A sort in
   * flight or a ranking already present means someone sorted since the reset,
   * so it stands down.
   *
   * Every sort runs with `autoSelect: false`. The centre is placed by the
   * centre effect above, which stops placing it once the user has acted — a
   * re-rank must not move someone who has started labelling.
   */
  private seedRankingIfUnranked(): void {
    this.seedTimer = null;
    const trigger = this.seedTrigger;
    const busy = this.sortState.sortBusy;
    const ranked = (this.sortState.sortOrder?.length ?? 0) > 0;
    if (!this.autopilotStateService.running) {
      if (!busy && !ranked) this.sortRunner.rerunCarriedSort(this.textSupported);
      return;
    }
    if (trigger === 'entry') return;
    if (this.sortRunner.newestSortKind() === 'learned' && (busy || ranked)) return;
    if (this.voteState.learnedSortAvailable) {
      // Supersedes a text or example seed still in flight (see `beginSort`).
      this.sortState.setSortMode('learned');
      this.sortRunner.onLearnedSort(false);
      return;
    }
    // Without learned sort, a seed in flight is already the one Autopilot wants.
    if (busy) return;
    this.onAutopilotStart(false);
  }

  /** Run {@link seedRankingIfUnranked} after {@link SEED_DELAY_MS}. A second
   *  call supersedes the first, so the seed runs once however many triggers
   *  ride the same vote load — as the stronger of them: an entry seed never
   *  downgrades a switch or retrain seed it replaces. */
  private scheduleSeedRanking(trigger: SeedTrigger): void {
    const merged = this.seedTimer && this.seedTrigger !== 'entry' ? this.seedTrigger : trigger;
    this.cancelSeedRanking();
    this.seedTrigger = merged;
    this.seedTimer = setTimeout(() => this.seedRankingIfUnranked(), this.SEED_DELAY_MS);
  }

  /** Drop a scheduled seed (a further pair switch, or the view closing). */
  private cancelSeedRanking(): void {
    if (this.seedTimer) clearTimeout(this.seedTimer);
    this.seedTimer = null;
    this.pendingSeed = null;
  }

  /**
   * Load the votes this window trains from, ending any live Find session first.
   *
   * Find fills the *same* per-detector vote dicts as training does, but with
   * the detector's own call for every item in the dataset — a presumption, not
   * a human decision. Read as votes they make the whole collection look
   * labeled, which lands Autopilot in a terminal phase the moment the user
   * arrives, and the server-side find-mode guard keeps every vote cast here out
   * of the labelset (#3212). Entering the Train window is the statement that
   * this is training, so it says so before it reads the votes.
   *
   * The load runs either way: a failed hand-off is no reason to leave the
   * window with no votes at all.
   */
  private loadTrainingVotes(): void {
    this.detectorsFindApi
      .endFindSession()
      .pipe(this.pairScope.scoped())
      .subscribe({
        next: () => this.voteState.loadVotes(),
        error: () => this.voteState.loadVotes(),
      });
  }

  ngOnDestroy(): void {
    this.sortState.stopFindProgressTracking();
    this.cancelSeedRanking();
    this.cancelAutoPop('left');
    this.cancelAutoPop('right');
    this.cancelSnapOnLoad();
    if (this.animatePopTimer) clearTimeout(this.animatePopTimer);
    // `pairScope` is component-provided, so Angular fires its scope on destroy.
    this.voteState.stopPolling();
    // Toasty's hand-off speaks for this view. The header shows it on Tune and
    // Browse too, so a run's "trained!" left up would greet the user there
    // after a trip through the Dashboard (#5354).
    this.autopilotStateService.handoff.set(null);
  }

  // --- Divider drag ---

  /** Min width the left divider can drag to: a folded side's starts at its strip. */
  get leftMin(): number {
    return this.leftCollapsed() ? this.COLLAPSED_WIDTH : this.LEFT_MIN;
  }

  get rightMin(): number {
    return this.rightCollapsed() ? this.COLLAPSED_WIDTH : this.RIGHT_MIN;
  }

  onLeftWidthChange(width: number): void {
    // Grabbing the divider supersedes any pending icon-size auto-pop.
    this.cancelAutoPop('left');
    if (!this.dragOpens('left', width)) return;
    this.leftWidth.set(width);
    this.layoutRef().nativeElement.style.setProperty('--left-width', `${width}px`);
  }

  onLeftResizeEnd(width: number): void {
    this.cancelAutoPop('left');
    if (this.leftCollapsed()) return;
    this.leftWidth.set(width);
    this.popPanelTight('left');
  }

  onRightWidthChange(width: number): void {
    this.cancelAutoPop('right');
    if (!this.dragOpens('right', width)) return;
    this.rightWidth.set(width);
    this.layoutRef().nativeElement.style.setProperty('--right-width', `${width}px`);
  }

  onRightResizeEnd(width: number): void {
    this.cancelAutoPop('right');
    if (this.rightCollapsed()) return;
    this.rightWidth.set(width);
    this.popPanelTight('right');
  }

  /** A folded side's divider does nothing until it is dragged out past the
   *  panel's minimum, which opens the side there. False while it stays folded. */
  private dragOpens(side: PanelSide, width: number): boolean {
    const folded = side === 'left' ? this.leftCollapsed() : this.rightCollapsed();
    if (!folded) return true;
    if (width < (side === 'left' ? this.LEFT_MIN : this.RIGHT_MIN)) return false;
    this.panelHide.set(side, false);
    return true;
  }

  /** Snap one panel down to the minimum width that still shows its current grid
   *  column count, then clamp and persist. Shared by the divider drag-release
   *  handlers, the icon-size auto-pop, and the on-load snap. The drag/auto-pop
   *  callers animate the snap so every pop looks the same; the on-load caller
   *  passes `animate = false` so the panel simply appears tight instead of
   *  visibly shrinking as the view opens. No-op for the snap step when the panel
   *  isn't in grid mode; the width is still persisted so drag-release always
   *  records where the user left the divider, and a left snap is owed until
   *  the grid mounts (see {@link leftSnapOwed}). */
  private popPanelTight(side: 'left' | 'right', animate = true): void {
    const selector = side === 'left' ? 'vt-left-panel' : 'vt-right-panel';
    const panelEl = this.layoutRef().nativeElement.querySelector(selector) as HTMLElement | null;
    const currentWidth = side === 'left' ? this.leftWidth() : this.rightWidth();
    const snapped = panelEl ? snapPanelWidthToGridColumns(panelEl, currentWidth) : null;
    if (side === 'left') this.leftSnapOwed = snapped === null;
    if (snapped !== null) {
      const layoutWidth = this.layoutRef().nativeElement.getBoundingClientRect().width;
      const otherWidth = side === 'left' ? this.rightExtent() : this.leftExtent();
      const max = layoutWidth - this.DIVIDER_TOTAL - this.CENTER_MIN - otherWidth;
      const min = side === 'left' ? this.LEFT_MIN : this.RIGHT_MIN;
      const clamped = Math.max(min, Math.min(max, snapped));
      if (clamped !== currentWidth) {
        if (animate) this.animatePop();
        const widthSignal = side === 'left' ? this.leftWidth : this.rightWidth;
        widthSignal.set(clamped);
        this.layoutRef().nativeElement.style.setProperty(`--${side}-width`, `${clamped}px`);
      }
    }
    this.panelState.savePanelPx(side, side === 'left' ? this.leftWidth() : this.rightWidth());
  }

  // --- Snap on load ---

  /** Pending animation-frame ids for the on-load snap poll, one per side, so
   *  ``ngOnDestroy`` can cancel a poll still waiting for the grid to lay out. */
  private snapLoadFrames: Record<'left' | 'right', number | null> = { left: null, right: null };

  /** Snap both panels tight to their grid columns once, after a fresh content
   *  load. On open, ``applyPanelPx`` restores the saved width verbatim — which
   *  may sit wider than the grid needs, leaving a gap between the last thumbnail
   *  column and the panel edge. The divider-drag handlers snap on release, so
   *  the gap "heals" the instant the user touches the divider; this performs the
   *  same snap at load so the user never sees the gap in the first place. */
  private snapPanelsOnLoad(): void {
    this.snapWhenGridReady('left');
    // A folded right has no grid to measure; it snaps when it opens instead.
    if (!this.rightCollapsed()) this.snapWhenGridReady('right');
  }

  /** Snap `side` tight once its grid has laid out. ``snapPanelWidthToGridColumns``
   *  needs the panel at its applied width with a real ``--grid-goal-width`` and a
   *  nonzero client width; on first open those land a frame or two after the
   *  medias arrive, so poll a bounded number of animation frames until it can
   *  read a column count, then snap without animating. A left poll that runs
   *  out leaves the snap owed, for the grid's mount to retry. */
  private snapWhenGridReady(side: 'left' | 'right', attempt = 0): void {
    const MAX_ATTEMPTS = 60;
    const selector = side === 'left' ? 'vt-left-panel' : 'vt-right-panel';
    const panelEl = this.layoutRef().nativeElement.querySelector(selector) as HTMLElement | null;
    const currentWidth = side === 'left' ? this.leftWidth() : this.rightWidth();
    const ready = panelEl != null && snapPanelWidthToGridColumns(panelEl, currentWidth) !== null;
    if (ready) {
      this.snapLoadFrames[side] = null;
      this.popPanelTight(side, false);
      return;
    }
    if (attempt >= MAX_ATTEMPTS) {
      this.snapLoadFrames[side] = null;
      if (side === 'left') this.leftSnapOwed = true;
      return;
    }
    this.snapLoadFrames[side] = requestAnimationFrame(() => this.snapWhenGridReady(side, attempt + 1));
  }

  private cancelSnapOnLoad(): void {
    for (const side of ['left', 'right'] as const) {
      const frame = this.snapLoadFrames[side];
      if (frame !== null) cancelAnimationFrame(frame);
      this.snapLoadFrames[side] = null;
    }
  }

  // --- Icon-size auto-pop ---

  /** Right-pane grid goal width for the active media type. The right pane owns
   *  its own size key (`grid_icon_size_right`); the left one lives on
   *  `panelState`. Both are `perMediaType` prefs over the settings signal. */
  private readonly gridIconSizeRight = this.settingsState.perMediaType<string>(
    'grid_icon_size_right',
    this.panelState.mediaType,
    { fallback: 'M' },
  );

  private currentRightGoalWidth(): number {
    return iconSizeToGoalWidth(this.gridIconSizeRight.value());
  }

  /** Record the current goal widths as the no-pop baseline for the active media
   *  type, and drop any pending pops. Called on a media-type switch so the
   *  goal-width change a switch carries is absorbed without popping. */
  private captureAutoPopBaseline(): void {
    this.autoPopMediaType = this.panelState.currentMediaType;
    this.lastGoalWidthLeft = this.panelState.gridGoalWidthLeft;
    this.lastGoalWidthRight = this.currentRightGoalWidth();
    this.cancelAutoPop('left');
    this.cancelAutoPop('right');
  }

  /** Compare the new goal width against the baseline for `side`; if it changed
   *  (a real icon-size bump, not the first observation), debounce a re-pop. */
  private maybeScheduleAutoPop(side: 'left' | 'right', goalWidth: number): void {
    const last = side === 'left' ? this.lastGoalWidthLeft : this.lastGoalWidthRight;
    if (side === 'left') this.lastGoalWidthLeft = goalWidth;
    else this.lastGoalWidthRight = goalWidth;
    if (last === null || last === goalWidth) return;
    this.cancelAutoPop(side);
    const timer = setTimeout(() => {
      if (side === 'left') this.leftPopTimer = null;
      else this.rightPopTimer = null;
      this.popPanelTight(side);
    }, this.AUTO_POP_DELAY);
    if (side === 'left') this.leftPopTimer = timer;
    else this.rightPopTimer = timer;
  }

  private cancelAutoPop(side: 'left' | 'right'): void {
    const timer = side === 'left' ? this.leftPopTimer : this.rightPopTimer;
    if (timer) clearTimeout(timer);
    if (side === 'left') this.leftPopTimer = null;
    else this.rightPopTimer = null;
  }

  /** Enable the grid-template-columns transition for one auto-pop, then strip it
   *  so live divider dragging stays instant. */
  private animatePop(): void {
    const el = this.layoutRef().nativeElement;
    el.classList.add('layout--animate-pop');
    if (this.animatePopTimer) clearTimeout(this.animatePopTimer);
    this.animatePopTimer = setTimeout(() => {
      el.classList.remove('layout--animate-pop');
      this.animatePopTimer = null;
    }, this.AUTO_POP_ANIM_MS);
  }

  // --- Data loading ---

  private loadSettings(): void {
    this.settingsState.load();
  }

  private startStatusPolling(): void {
    // adaptivePoll never overlaps GETs (a backend slower than the interval no
    // longer has every /api/labeling-status read cancelled by the next tick,
    // which used to freeze this panel permanently), eases to a heartbeat once
    // the status stops changing, and pauses while the tab is hidden. Poll
    // errors are absorbed inside adaptivePoll, so a transient failure skips a
    // single tick instead of tearing the poll down for the view's lifetime.
    this.statusPolling$ = adaptivePoll(() => this.sortingApi.getLabelingStatus(), {
      fastMs: 2000,
      slowMs: 10000,
    })
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (status) => {
          this.labelingStatus.set(status);
        },
      });
  }

  // --- Sort handlers ---
  //
  // The sorts themselves live on `SortRunnerService` (component-provided, so it
  // can use the same pair scope this view does). What is left here is the
  // template's event surface: one line each, no logic.

  onSortModeChange(mode: SortMode): void {
    this.sortRunner.onSortModeChange(mode);
  }

  onLoadMore(): void {
    this.sortRunner.onLoadMore();
  }

  onTextSort(text: string): void {
    this.sortRunner.onTextSort(text);
  }

  onLearnedSort(autoSelect = true): void {
    this.sortRunner.onLearnedSort(autoSelect);
  }

  onSortCancel(): void {
    this.sortRunner.onSortCancel();
  }

  onLoadSort(): void {
    // Re-sort using existing load sort results when switching back to load mode
  }

  onModelSelected(modelId: string): void {
    this.sortRunner.onModelSelected(modelId);
  }

  onExampleSortStarted(data: unknown): void {
    this.sortRunner.onExampleSortStarted(data);
  }

  // --- Select mode ---

  onSelectModeChange(mode: SelectMode): void {
    this.sortRunner.onSelectModeChange(mode);
  }

  // --- Balance ---

  onBetaChange(value: number): void {
    this.sortRunner.onBetaChange(value);
  }

  /**
   * Autopilot runs the Spot Check step itself when the labels separate weakly (#4496): the
   * server's `check_due`, read once a learned sort has landed. Only past Autopilot's opening: on
   * the text or example sort no detector is trained, so there is neither a separation to read nor
   * a list to check. Never over another step.
   */
  private runDueCheck(): void {
    if (!this.autopilotStateService.running) return;
    if (AUTOPILOT_OPENING.has(this.autopilotStateService.state.phase)) return;
    // Past Done Autopilot has stopped (#5774): a check would deal picks over the stop.
    if (this.autopilotStateService.state.doneReached) return;
    if (this.spotCheck() !== null || this.showResortPrompt()) return;
    this.autopilotStateService.beginSpotCheck('weak');
  }

  /**
   * The next item: the Spot Check step's next pick while it runs (#5136),
   * else the Sort + Select rule's.
   */
  private advance(excludeId?: number): void {
    if (this.spotCheck() !== null) this.spotRun.advance(excludeId);
    else this.sortRunner.autoSelectNext(excludeId);
  }

  /**
   * The check ended on its own (finished, or refused by the server): the
   * piles catch up on the votes it recorded, and the line is re-read, as the
   * check may have re-cut it. The check is advisory (#4452): it reports on the
   * line and never moves it. No re-sort here: the owner's model is that
   * *later* votes retrain and move the list under a result, and the next
   * ordinary vote does that as usual. An advance waiting on the check is the
   * step underneath's to make.
   */
  private onSpotCheckEnded(owed: boolean): void {
    this.awaitingLine.set(true);
    this.autopilotStateService.endSpotCheck();
    this.voteState.loadVotes();
    this.labelsetState.refresh();
    this.sortRunner.refreshLine(() => this.awaitingLine.set(false));
    if (owed && this.autopilotStateService.running) this.sortRunner.autoSelectNext();
  }

  // --- Media selection ---

  onMediaSelect(id: number): void {
    this.strayLabelId.set(null);
    this.centreProvisional = false;
    this.pickedWhileDone.set(id);
    this.pickedLabel.set(this.labelOf(id));
    this.mediaState.selectMedia(id);
  }

  /**
   * Down / Up from the centre pane (#4032).
   *
   * `back` walks the trail of items already voted on, one press per step, and
   * counts as an explicit pick (so the "nothing left" pane gets out of the
   * way, exactly as clicking the item in a pile would). `forward` is the user
   * saying they are done looking back: it returns them to the item the walk
   * started from (#4306), or — with no walk to end — takes the same advance a
   * vote makes and releases that pick.
   *
   * While the "nothing left" pane is up the user is standing on no item, even
   * though the selection still names the last one shown, so the walk records
   * `null` as its start and `forward` from it lands back on the pane.
   */
  onNavigate(direction: NavDirection): void {
    this.centreProvisional = false;
    // Off a stray label, ↑ is "back to where I was": the item still selected
    // underneath it. ↓ walks back from that item as it always does.
    if (this.strayLabelId() !== null) {
      this.strayLabelId.set(null);
      if (direction === 'forward') return;
    }
    const here = this.centreExhausted() ? null : this.mediaState.selectedId();
    if (direction === 'back') {
      const id = this.voteHistory.stepBack(here);
      if (id !== null) this.onMediaSelect(id);
      return;
    }
    const origin = this.voteHistory.stepForward(here);
    if (origin !== null) {
      this.onMediaSelect(origin);
      return;
    }
    this.pickedWhileDone.set(null);
    this.advance();
  }

  /**
   * A label picked in the Labels pile whose item is not in this dataset
   * (#5769). The centre shows it from the labelset in place of the selected
   * item, which stays selected underneath. It is the user acting, so the
   * entry-time placement stands down, as for any pick.
   */
  onStrayLabelSelect(elem: DetectorLabelView): void {
    this.centreProvisional = false;
    this.strayLabelId.set(elem.id);
  }

  /** A vote on the stray label from the centre: it goes to the labelset, as a vote in the pile does. */
  onStrayLabelVoted(event: StrayLabelVote): void {
    this.labelsetState.vote(event.id, event.vote);
  }

  // --- Right-click media context menu ---

  contextMenuOpen = false;
  contextMenuX = 0;
  contextMenuY = 0;
  contextMenuMediaId: number | null = null;
  contextMenuItems: ContextMenuItem[] = [];

  /** Pending crop modal state. When set, the user has chosen a "Crop and …"
   *  action and we have fetched the media bytes; the crop modal renders. */
  readonly cropPending = signal<{
    file: File;
    mediaId: number;
    /** The dataset the bytes were read from, for the item's blur state. */
    datasetId: string;
    mediaType: string;
    /** What to do after the crop is confirmed. */
    action: 'sort' | 'seed';
  } | null>(null);

  onMediaContextRequest(event: { id: number; x: number; y: number }): void {
    const media = this.mediaState.mediasSignal().find((m) => m.id === event.id);
    this.contextMenuItems = buildMediaContextMenuItems(media?.media_type ?? '', {
      showInPhoto: this.sourcePhoto.offered(),
    });
    this.contextMenuMediaId = event.id;
    this.contextMenuX = event.x;
    this.contextMenuY = event.y;
    this.contextMenuOpen = true;
  }

  onContextMenuAction(action: string): void {
    const mediaId = this.contextMenuMediaId;
    this.dismissContextMenu();
    if (mediaId == null) return;

    if (action === 'sort') {
      this.runExampleSortById(mediaId);
    } else if (action === 'seed') {
      this.openSeedNewDetector(mediaId);
    } else if (action === 'crop-sort' || action === 'crop-seed') {
      this.openCropOverlay(mediaId, action === 'crop-sort' ? 'sort' : 'seed');
    } else if (action === 'show-in-photo') {
      this.sourcePhoto.open(mediaId);
    }
  }

  dismissContextMenu(): void {
    this.contextMenuOpen = false;
    this.contextMenuMediaId = null;
  }

  private runExampleSortById(mediaId: number, cropParams?: Record<string, unknown>): void {
    this.sortRunner.runExampleSortById(mediaId, this.mediaDisplayName(mediaId), cropParams);
  }

  private openSeedNewDetector(mediaId: number, cropParams?: Record<string, unknown>): void {
    const media = this.mediaState.mediasSignal().find((m) => m.id === mediaId);
    this.newThingFlows.openNewDetector({
      defaultMediaType: media?.media_type ?? '',
      datasetEmbedder: media?.embedder ?? '',
      datasetEmbedders: media?.embedders ?? [],
      datasetId: this.activeContext.datasetId,
      seedMediaId: mediaId,
      seedCropParams: cropParams,
    });
  }

  private openCropOverlay(mediaId: number, action: 'sort' | 'seed'): void {
    const media = this.mediaState.getMedia(mediaId);
    if (!media) return;
    const mediaType = media.media_type;
    const datasetId = this.activeContext.datasetId;
    const url =
      mediaType === 'audio'
        ? this.activeContext.mediaUrl(`/api/medias/${mediaId}/audio`)
        : this.activeContext.mediaUrl(`/api/medias/${mediaId}/image`);

    this.sortState.setSortBusy(true);
    this.sortState.setSortStatus('Loading media for crop…');
    fetch(url, { credentials: 'same-origin' })
      .then((r) => {
        if (!r.ok) throw new Error(`Failed to fetch media (${r.status})`);
        return r.blob();
      })
      .then((blob) => {
        const name = media.filename || `media_${mediaId}`;
        const file = new File([blob], name, { type: blob.type });
        this.cropPending.set({ file, mediaId, datasetId, mediaType, action });
        this.sortState.setSortBusy(false);
        this.sortState.setSortStatus('');
      })
      .catch((err) => {
        this.sortState.setSortBusy(false);
        this.sortState.setSortStatus('');
        this.toast.error({ message: err?.message || 'Failed to load media for crop' });
      });
  }

  onCropConfirmed(result: MediaCropResult): void {
    const pending = this.cropPending();
    this.cropPending.set(null);
    if (!pending) return;
    const cropParams = result.cropParams as Record<string, unknown> | undefined;
    if (pending.action === 'sort') {
      this.runExampleSortById(pending.mediaId, cropParams);
    } else {
      this.openSeedNewDetector(pending.mediaId, cropParams);
    }
  }

  onCropCancelled(): void {
    this.cropPending.set(null);
  }

  private refreshTrainableModelName(modelId: string): void {
    if (!modelId) {
      this.setTrainableModel(null);
      return;
    }
    this.detectorsRegistryApi.getRegistry().pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (resp) => {
        this.setTrainableModel(resp.detectors.find((m: DetectorRegistryEntry) => m.id === modelId) ?? null);
      },
      error: () => {
        this.setTrainableModel(null);
      },
    });
  }

  private setTrainableModel(entry: DetectorRegistryEntry | null): void {
    const name = entry?.name || null;
    this.trainableModelId = entry && name ? entry.id : null;
    this.trainableModelName.set(name);
  }

  onHoverVote(event: { id: number; vote: 'good' | 'bad' }): void {
    if (this.readOnly()) {
      this.refuseReadOnlyVote();
      return;
    }
    this.voteState
      .submitToggleVoteAndRecord(event.id, event.vote, this.mediaDisplayName(event.id))
      .pipe(this.pairScope.scoped())
      .subscribe({
        next: () => {
          this.onMediaVoted(event);
        },
      });
  }

  /** A vote on a received detector, from somewhere without its own disabled
   *  state (a grid card, the Labels panel): say why, and offer the way out. */
  private refuseReadOnlyVote(): void {
    this.toast.warning({
      message: `${READ_ONLY_HINT}: this detector's labels are its owner's.`,
      action: { label: 'Fork', title: 'Make a copy of your own that you can vote on', onClick: () => this.onFork() },
      dedupKey: 'read-only-vote',
    });
  }

  /** Fork the active received detector; {@link followForks} moves Train to the copy. */
  onFork(): void {
    const detector = this.activeDetector.detector();
    if (detector) void this.sharingFlows.fork(detector, { askName: true });
  }

  /**
   * Carry on in the copy when the detector Train is on is forked — from the
   * read-only line, or from the toast a refused vote raised: once the registry
   * lists the copy, switch to it, where voting is open.
   */
  private followForks(): void {
    this.sharingFlows.forked$
      .pipe(
        filter(({ sourceId }) => sourceId === this.activeDetector.detectorId()),
        switchMap(({ entry }) => {
          const datasetId = this.activeContext.datasetId;
          return this.datasetState.detectors$.pipe(
            filter((list) => list.some((d) => d.id === entry.id)),
            take(1),
            map(() => ({ datasetId, detectorId: entry.id })),
          );
        }),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe(({ datasetId, detectorId }) => this.contextSwitch.switchTo(datasetId, detectorId));
  }

  private mediaDisplayName(id: number): string {
    const m = this.mediaState.getMedia(id);
    return m?.filename || m?.origin_name || `#${id}`;
  }

  /**
   * Prefetch the images the auto-advance would land on next (#3896).
   *
   * Only `image` media: the other types paint through their own viewers
   * (audio waveform, video frame), which this prefetch does not warm. The queue
   * stops at the first non-image pick rather than skipping it, since the order
   * of the fetches is the order the reviewer will need them in.
   */
  private warmUpcomingImages(currentId: number | null, upcoming: number[]): void {
    this.mediaPrefetch.prefetch(
      imageUrlsWhileImages(upcoming, (id) => this.mediaState.getMedia(id)?.media_type, (path) =>
        this.activeContext.mediaUrl(path),
      ),
      currentId === null ? [] : [this.activeContext.mediaUrl(`/api/medias/${currentId}/image`)],
    );
  }

  onMediaVoted(event: { id: number; vote: 'good' | 'bad' }): void {
    // A vote is labelling: from here the advance places the centre, and the
    // re-rank the vote schedules must not.
    this.centreProvisional = false;
    // Back to labelling, so the "nothing left" pane is welcome again if the
    // advance below has nowhere to go — see {@link pickedWhileDone}.
    this.pickedWhileDone.set(null);
    // Local vote state is already reconciled from the POST response inside
    // submitToggleVote; loadVotes() only refreshes derived counters.
    this.voteState.loadVotes();
    // In train mode the right pane's Good/Bad piles are sourced from the
    // labelset (not the cid-based vote signals), and the labelset only repaints
    // on its 1500ms poll — so a just-cast vote takes up to that long to land in
    // a pile. Kick an immediate labelset refresh so the new label appears as
    // soon as the server has it, instead of waiting for the next poll tick.
    // No-op when no detector is being trained (refresh() bails on a null model).
    this.labelsetState.refresh();
    this.advance(event.id);
    // A learned ranking held behind the typed query's set re-sorts on every
    // vote too, as Autopilot asks from it (#4736). Not in the Spot Check step:
    // its picks come off the ranking it fixed, and the vote after it retrains.
    if (
      this.spotCheck() === null
      && (this.sortState.sortMode === 'learned' || this.sortRunner.queryHeld)
      && this.voteState.learnedSortAvailable
    ) {
      this.sortRunner.scheduleLearnedSort(false);
    }
    this.checkResortPrompt(event);
  }

  // --- Indicators ---

  onIndicatorClick(name: string): void {
    const metricMap: Record<string, ProgressMetric> = {
      smart: 'smart',
      stable: 'stable',
      span: 'diverse',
    };
    const metric = metricMap[name];
    if (metric) {
      this.progressModalMetric = metric;
    }
  }

  onProgressModalClosed(): void {
    this.progressModalMetric = null;
  }

  // --- Autopilot ---

  /**
   * Whether the active dataset's embedder can embed text queries. Drives the
   * Text-sort gate and the Autopilot availability check. Defaults to ``true``
   * until medias / the embedder registry have loaded so we never hide a
   * working feature on missing metadata.
   */
  get textSupported(): boolean {
    const medias = this.mediaState.mediasSignal();
    if (medias.length === 0) return true;
    const first = medias[0];
    const names = first.embedders ?? (first.embedder ? [first.embedder] : []);
    return this.embedderCaps.supportsTextAny(names);
  }

  /**
   * True when Autopilot has no way to seed its first sort: the dataset's
   * embedder can't search by text, the detector carries no media-example seed,
   * and there aren't yet enough labels for Learn sort. Bound into the
   * left-panel to disable the Autopilot tab; it re-enables automatically once
   * the user labels a good and a bad (Learn sort becomes available). Also
   * true for a received detector ({@link readOnly}), until it is forked.
   */
  get autopilotDisabled(): boolean {
    // Every Autopilot step asks for votes, which a received detector refuses.
    if (this.readOnly()) return true;
    if (this.textSupported) return false;
    if (this.labelSession.mediaExampleFilenames.length > 0) return false;
    // The labelset only means anything once `/api/votes` has answered for the
    // pair on screen; until then its zeroed counts read as "no labels" when
    // they mean "not loaded yet". A pair switch spends a window in exactly that
    // state, and on a no-text dataset that window used to *stop* Autopilot mid
    // switch (left-panel falls back to Manual and emits `autopilotStop`) — for
    // good, since nothing re-enters Autopilot when the counts come back. That
    // left the new pair with no ranking at all and no way back short of a
    // re-entry, which is the visible half of #3510.
    if (!this.voteState.votesLoaded) return false;
    return !this.voteState.learnedSortAvailable;
  }

  /**
   * Autopilot just activated (on entry, on the tab switch, or on a seeded
   * re-rank): set the Select mode its phase calls for and fire the seed sort.
   *
   * @param autoSelect Whether the seed sort may move the centre viewer. False on
   *                   the pair-switch path, and ignored while the centre is
   *                   {@link centreProvisional} (Autopilot's activation on
   *                   entry): the centre effect places the item then.
   */
  onAutopilotStart(autoSelect = true): void {
    const selects = autoSelect && !this.centreProvisional;
    // Initialize re-sort tracking
    this.resortVoteCount = 0;
    this.resortNextThreshold = this.resortInterval;
    this.resortCapShown = false;
    this.resetResortSortTally();

    const state = this.autopilotStateService.state;
    const phase = state.phase;

    // For phases beyond 'good', the phase-transition subscription already set
    // the correct selectMode and (for 'hard') triggered a learned sort.
    // Only override selectMode for the seed-sort 'good' and 'more' phases.
    if (phase === 'good' || phase === 'more') {
      this.sortState.setSelectMode('top');
    }

    // Retrain mode: the subscription already set sortMode='learned' and
    // kicked off learned sort for whatever phase we're in.  Nothing more to do.
    // Nor for a document dataset's walk, which draws off the learned sort too
    // (#4488).
    if (state.retrainMode || (phase === 'more' && state.dryRunStop)) {
      return;
    }

    // For 'hard' and later phases the subscription already triggered learned
    // sort; no text/media sort needed.  For the seed-sort phases ('good',
    // 'bad', 'more'), kick off the text/media sort so the user has results.
    if (phase === 'good' || phase === 'bad' || phase === 'more') {
      const textQuery = this.labelSession.textQuery;
      const hasMediaExamples = this.labelSession.mediaExampleFilenames.length > 0;
      this.pendingSeedAutoSelect = selects;
      if (textQuery) {
        // Defer until both medias and the embedder registry are loaded so the
        // no-text check in `triggerAutopilotTextSort` is reliable.
        if (this.mediaState.mediasSignal().length > 0 && this.embedderCaps.infos() !== null) {
          this.triggerAutopilotTextSort(selects);
        } else {
          this.autopilotTextSortPending = true;
        }
      } else if (hasMediaExamples) {
        if (this.mediaState.mediasSignal().length > 0) {
          this.triggerAutopilotMediaSort(selects);
        } else {
          this.autopilotMediaSortPending = true;
        }
      } else if (selects) {
        // No sort query configured; try to select from existing sort results.
        this.sortRunner.autoSelectNext();
      }
    }
  }

  /**
   * Whether Autopilot still wants the text / example seed sort that
   * {@link onAutopilotStart} deferred until the medias loaded: it is running,
   * in a phase that draws off the seed ranking, and not in retrain mode, where
   * every phase draws off the learned sort.
   *
   * The deferral is armed on the retrain-mode *guess* Autopilot makes as it
   * activates, and on entry the labelset's first real reading can overturn
   * that guess — and move the phase onto the learned sort — before the medias
   * arrive (#3535). A seed fired after that would be the newest sort and
   * replace the learned ranking (#4318).
   */
  private get autopilotSeedWanted(): boolean {
    const { phase, retrainMode, dryRunStop } = this.autopilotStateService.state;
    return !retrainMode && (phase === 'good' || phase === 'bad' || (phase === 'more' && !dryRunStop));
  }

  /**
   * Whether this Autopilot run keeps its typed query's set on screen while
   * the learned sort says the query still holds (#4736): a run that opened on
   * the typed query's text sort. The server's mark is the labels' count and
   * the space only, so the run has to be one whose screen is that query's: not
   * an example opening (or one the re-sort prompt moved to an example), not
   * retrain mode, which never shows a seed sort, and not a document dataset's
   * walk, which shows the learned sort from its opening (#4488). Autopilot off,
   * every learned sort is the user's and goes on screen.
   */
  private get autopilotHoldsTypedQuery(): boolean {
    const { retrainMode, dryRunStop } = this.autopilotStateService.state;
    return this.autopilotStateService.running && !retrainMode && !dryRunStop && !!this.labelSession.textQuery;
  }

  private triggerAutopilotTextSort(autoSelect = true): void {
    const textQuery = this.labelSession.textQuery;
    if (!textQuery) return;
    // No-text dataset, text-hint-only detector: the dataset's embedder can't
    // embed the query, so don't fire a sort that's guaranteed to fail. The
    // left-panel disables the Autopilot tab (see `autopilotDisabled`) and the
    // user labels manually until Learn sort re-enables Autopilot.
    if (!this.textSupported) return;
    this.sortRunner.onTextSort(textQuery, autoSelect);
  }

  private triggerAutopilotMediaSort(autoSelect = true): void {
    this.sortRunner.exampleSortByFilenames(this.labelSession.mediaExampleFilenames, autoSelect);
  }

  // --- Re-sort prompt ---

  private checkResortPrompt(event: { id: number; vote: 'good' | 'bad' }): void {
    // Only show during autopilot's "good" phase (sorting by example in top mode)
    if (!this.autopilotStateService.running) return;
    // Retrain mode uses learned sort instead of text/example; there is no
    // example to swap, so the resort prompt is irrelevant.
    if (this.autopilotStateService.state.retrainMode) return;
    // Eagerly check phase transition so we don't show the prompt after the user
    // has already found enough greens (the panel's ngOnChanges may not have run yet).
    this.autopilotStateService.checkPhaseTransition(
      this.voteState.goodVotes.size, this.voteState.badVotes.size,
      this.mediaState.mediasSignal().length,
    );
    const phase = this.autopilotStateService.state.phase;
    if (phase !== 'good') return;

    this.resortVoteCount++;
    this.resortSortClicks.update((n) => n + 1);
    // Local vote state is reconciled before the vote event fires, so this
    // skips a click that toggled an existing positive off.
    if (event.vote === 'good' && this.voteState.goodVotes.has(event.id)) {
      this.resortSortPositives.update((n) => n + 1);
    }
    // The click cap in the opening (#4903): Autopilot has stopped without the
    // Goods it needs, and a different sort is the way on, so the prompt comes up
    // there too, once, whatever its own count says.
    const atCap = !this.resortCapShown && cappedInOpening(this.autopilotStateService.state);
    if (this.resortVoteCount >= this.resortNextThreshold || atCap) {
      if (atCap) this.resortCapShown = true;
      // Determine current example info for the prompt
      if (this.labelSession.textQuery) {
        this.resortCurrentType.set('text');
        this.resortCurrentDisplay.set(this.labelSession.textQuery);
      } else if (this.labelSession.mediaExample) {
        this.resortCurrentType.set('media');
        this.resortCurrentDisplay.set(this.labelSession.mediaExample);
      } else {
        return; // No example to prompt about
      }
      this.showResortPrompt.set(true);
    }
  }

  onResortKeep(): void {
    this.showResortPrompt.set(false);
    // Multiply threshold by 1.5 for next prompt
    this.resortNextThreshold = Math.round(this.resortNextThreshold * 1.5);
    this.resortVoteCount = 0;
  }

  onResortNewExample(result: ResortResult): void {
    this.showResortPrompt.set(false);
    this.resortVoteCount = 0;
    // Reset threshold back to the base interval
    this.resortNextThreshold = this.resortInterval;
    this.resetResortSortTally();

    if (result.type === 'text') {
      this.labelSession.textQuery = result.value;
      this.labelSession.mediaExample = '';
      this.labelSession.examples = [{ type: 'text', value: result.value }];
      this.sortState.setSelectMode('top');
      this.triggerAutopilotTextSort();
    } else {
      // The re-sort prompt swaps in a single fresh example, replacing any
      // multi-example seed stack the detector started with. It steers the
      // sort, as a seed importer's example does, without being a Good the
      // user voted.
      this.labelSession.mediaExample = result.value;
      this.labelSession.textQuery = '';
      this.labelSession.examples = [{ type: 'media', value: result.value, labeled: false }];
      this.sortState.setSelectMode('top');
      this.triggerAutopilotMediaSort();
    }
    this.saveResortExample();
  }

  /**
   * Save the re-sort's example to the detector (#4801). Under the label quota
   * a typed-query detector's Find gives its stored query's own set (#4758),
   * and the next Train session opens on it, so a re-sort kept only here would
   * leave Find, and the next opening, on the old query. The Manual sort bar
   * saves nothing: it is a browse, not the detector's query.
   */
  private saveResortExample(): void {
    const detectorId = this.trainableModelId;
    if (!detectorId) return;
    this.detectorsRegistryApi.setExamples(detectorId, this.labelSession.examples).subscribe({
      error: () =>
        this.toast.error({
          message: "Couldn't save the new example to the detector",
          detail: 'Find keeps the example it had until it is saved.',
        }),
    });
  }

  private resetResortSortTally(): void {
    this.resortSortClicks.set(0);
    this.resortSortPositives.set(0);
  }

  onResortClosed(): void {
    // Treat closing the modal as "keep"
    this.onResortKeep();
  }

  onAutopilotRefocus(): void {
    this.advance();
  }

  /**
   * "Keep labeling in Manual" on Autopilot's Done stop (#5774): the same as
   * clicking the Manual tab, which stops Autopilot and remembers the choice.
   */
  onKeepLabelingManual(): void {
    this.leftPanel()?.setTab('manual');
  }

  /** Fold or open a side (#4673). The grid swaps the column between the
   *  side's width and its strip, so the open width survives the fold. */
  onTogglePanel(side: PanelSide): void {
    this.animatePop();
    this.panelHide.toggle(side);
  }

  onAutopilotEnabledChange(enabled: boolean): void {
    this.autopilotEnabled.set(enabled);
    this.settingsState.update({ autopilot_enabled: enabled }).subscribe();
  }

  onAutopilotStop(): void {
    const state = this.autopilotStateService.state;
    const phase = state.phase;
    const isMediaBased = !!this.labelSession.mediaExample && !this.labelSession.textQuery;
    // Retrain mode never used text/example sort, so stopping shouldn't switch
    // the UI back to it; keep learned sort selected for every phase.
    const earlySortMode: SortMode = state.retrainMode
      ? 'learned'
      : (isMediaBased ? 'load' : 'text');

    // Map autopilot phase to the same Sort + Select that autopilot was using.
    // A document dataset's walk and its Done draw off the learned sort's top
    // (#4488).
    if (state.dryRunStop && (phase === 'more' || phase === 'done')) {
      this.sortState.setSortMode('learned');
      this.sortState.setSelectMode('top');
    } else if (phase === 'good' || phase === 'more') {
      this.sortState.setSortMode(earlySortMode);
      this.sortState.setSelectMode('top');
    } else if (phase === 'bad') {
      this.sortState.setSortMode(earlySortMode);
      this.sortState.setSelectMode('hard');
    } else if (phase === 'hard' || phase === 'spot') {
      // Stopped inside the Spot Check step: back to the boundary's picks.
      this.sortState.setSortMode('learned');
      this.sortState.setSelectMode('hard');
    } else if (phase === 'new' || phase === 'done') {
      this.sortState.setSortMode('learned');
      this.sortState.setSelectMode('new');
    }

    // Deactivate autopilot state so resort prompt and phase logic stop firing.
    this.autopilotStateService.deactivate();
    this.showResortPrompt.set(false);
    // Drop any deferred seed sort that hasn't fired yet (e.g. we stopped before
    // medias finished loading) so it can't fire after autopilot is gone.
    this.autopilotTextSortPending = false;
    this.autopilotMediaSortPending = false;
  }

  // --- Panel width helpers ---

  /** Apply the panel widths saved for the active media type, clamping against
   *  the current layout bounds. Called when the media type changes or when
   *  fresh per-media-type settings come in. */
  private applyPanelPx(): void {
    const layoutWidth = this.layoutRef().nativeElement.getBoundingClientRect().width || 1200;
    const leftPx = this.panelState.getPanelPx('left');
    if (leftPx != null) {
      const leftMax = layoutWidth - this.DIVIDER_TOTAL - this.CENTER_MIN - this.rightExtent();
      this.leftWidth.set(Math.max(this.LEFT_MIN, Math.min(leftMax, leftPx)));
      this.layoutRef().nativeElement.style.setProperty('--left-width', `${this.leftWidth()}px`);
    }
    const rightPx = this.panelState.getPanelPx('right');
    if (rightPx != null) {
      const rightMax = layoutWidth - this.DIVIDER_TOTAL - this.CENTER_MIN - this.leftExtent();
      this.rightWidth.set(Math.max(this.RIGHT_MIN, Math.min(rightMax, rightPx)));
      this.layoutRef().nativeElement.style.setProperty('--right-width', `${this.rightWidth()}px`);
    }
  }


}
