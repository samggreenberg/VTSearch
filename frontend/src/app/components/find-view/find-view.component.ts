import { ChangeDetectionStrategy, Component, computed, DestroyRef, effect, ElementRef, inject, NgZone, OnDestroy, OnInit, signal, untracked, viewChild } from '@angular/core';
import { Router } from '@angular/router';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { CommonModule } from '@angular/common';
import { EMPTY, Subject, timer } from 'rxjs';
import { catchError, finalize, switchMap } from 'rxjs/operators';
import { LeftPanelComponent } from '../left-panel/left-panel.component';
import { CenterPanelComponent } from '../center-panel/center-panel.component';
import type { VoteHintId } from '../center-panel/voting-overlay/voting-overlay.component';
import type { Media } from '../../models/api.models';
import type { NavDirection } from '../../services/keyboard.service';
import { RightPanelComponent } from '../right-panel/right-panel.component';
import { ProgressBarComponent } from '../progress-bar/progress-bar.component';
import { ExportModalComponent } from '../modals/export-modal/export-modal.component';
import { LineTestPanelComponent } from './line-test-panel/line-test-panel.component';
import { LineTestResultComponent } from './line-test-result/line-test-result.component';
import { LineTestStageComponent } from './line-test-stage/line-test-stage.component';
import { SidePanelToggleComponent } from '../side-panel-toggle/side-panel-toggle.component';
import type { LabelFilter } from '../../services/sorting-api.service';
import { MediasApiService } from '../../services/medias-api.service';
import { DetectorsFindApiService } from '../../services/detectors-find-api.service';
import { DatasetsCrudApiService } from '../../services/datasets-crud-api.service';
import { DetectorsRegistryApiService } from '../../services/detectors-registry-api.service';
import { AutoFindSetupService } from '../../services/autofind-setup.service';
import { LineTestSessionService } from '../../services/line-test-session.service';
import { DashboardLoadingTasksService } from '../../services/dashboard-loading-tasks.service';
import { ToastService } from '../../services/toast.service';
import { VtDialogService } from '../../services/dialog.service';
import { ActiveContextService } from '../../services/active-context.service';
import { ActiveDetectorService } from '../../services/active-detector.service';
import { MediaStateService } from '../../services/media-state.service';
import { MediaMetadataCacheService } from '../../services/media-metadata-cache.service';
import { VoteStateService } from '../../services/vote-state.service';
import { VoteHistoryService } from '../../services/vote-history.service';
import { SortStateService, SortedItem } from '../../services/sort-state.service';
import { SortingApiService } from '../../services/sorting-api.service';
import { PairRecoveryService } from '../../services/pair-recovery.service';
import { PairScopeService } from '../../services/pair-scope.service';
import {
  MediaPrefetchService,
  PREFETCH_DEPTH,
  imageUrlsWhileImages,
} from '../../services/media-prefetch.service';
import { type FindSide, peekBoundaryQueue, pickBoundaryNext } from '../../utils/find-boundary-next';
import {
  SettingsStateService,
  type PerMediaTypePref,
} from '../../services/settings-state.service';
import { PanelHideStateService, type PanelSide } from '../../services/panel-hide-state.service';
import { BrowseSubsetService } from '../../services/browse-subset.service';
import { BrowseSubsetPrepService } from '../../services/browse-subset-prep.service';
import {
  ProgressBarState,
  formatEta,
  progressBarState,
} from '../../utils/format-progress';
import { iconSizeToGoalWidth, snapPanelWidthToGridColumns } from '../../utils/grid-icon-size';
import { lineBalanceFrom } from '../../utils/line-balance';
import { testLineState } from '../../utils/line-test';
import type { LostPass } from '../../utils/find-pass';
import { quotaNote } from '../../utils/label-quota';
import type { LabelQuota } from '../../generated/api-client/models/label-quota';
import {
  coerceFocusMode,
  coerceNonEmptyString,
  coercePx,
  type FocusMode,
} from '../../utils/settings-coerce';

/**
 * How long the balance picker has to settle before its `POST /api/balance`
 * goes out.  Short enough to feel immediate, long enough that arrowing
 * through the balances (a focused radio group emits a `change` per key)
 * coalesces into a single round trip instead of a burst of racing ones.
 */
const BALANCE_POST_DEBOUNCE_MS = 150;

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-find-view',
  standalone: true,
  imports: [
    CommonModule,
    LeftPanelComponent,
    CenterPanelComponent,
    RightPanelComponent,
    ProgressBarComponent,
    ExportModalComponent,
    LineTestPanelComponent,
    LineTestStageComponent,
    LineTestResultComponent,
    SidePanelToggleComponent,
  ],
  templateUrl: './find-view.component.html',
  styleUrl: './find-view.component.scss',
  providers: [PairScopeService, LineTestSessionService],
})
export class FindViewComponent implements OnInit, OnDestroy {
  private mediasApi = inject(MediasApiService);
  private detectorsFindApi = inject(DetectorsFindApiService);
  private datasetsCrudApi = inject(DatasetsCrudApiService);
  private detectorsRegistryApi = inject(DetectorsRegistryApiService);
  private autofindSetup = inject(AutoFindSetupService);
  private router = inject(Router);
  private loadingTasksSvc = inject(DashboardLoadingTasksService);
  private toast = inject(ToastService);
  private dialog = inject(VtDialogService);
  private ngZone = inject(NgZone);
  private activeContext = inject(ActiveContextService);
  private pairRecovery = inject(PairRecoveryService);
  private activeDetector = inject(ActiveDetectorService);
  mediaState = inject(MediaStateService);
  voteState = inject(VoteStateService);
  private voteHistory = inject(VoteHistoryService);
  sortState = inject(SortStateService);
  private sortingApi = inject(SortingApiService);
  private settingsState = inject(SettingsStateService);
  /** Public: the template hands the left panel `panelHide.left()`. */
  readonly panelHide = inject(PanelHideStateService);
  private browseSubset = inject(BrowseSubsetService);
  /** Public: the wait overlay binds this service's progress signals directly. */
  browsePrep = inject(BrowseSubsetPrepService);
  /** Component-provided. Public: the header binds `pairScope.datasetName()`. */
  readonly pairScope = inject(PairScopeService);
  /**
   * Component-provided: the Tune autopilot's session (#4524), the test of the
   * line over this pair's Find pass. The three panes read it; the view starts
   * it once the pass lands and the Autopilot tab is up.
   */
  readonly lineTest = inject(LineTestSessionService);
  private readonly mediaPrefetch = inject(MediaPrefetchService);
  private readonly metadataCache = inject(MediaMetadataCacheService);

  readonly layoutRef = viewChild.required<ElementRef<HTMLElement>>('layout');
  readonly centerPanel = viewChild(CenterPanelComponent);

  /** The loaded medias' type, which every per-media panel preference is keyed
   *  on. Written from the media-state effect and read by the `computed`s below,
   *  so it has to be a signal for those to re-resolve on a switch. */
  private readonly currentMediaType = signal('');

  /**
   * The five per-media-type panel preferences, bound to {@link currentMediaType}
   * through `SettingsStateService.perMediaType` (issue #3447). Each is a
   * `computed` over the settings signal, replacing the shadow `Record` + the
   * effect that mirrored settings into it + the second re-derivation on a
   * media-type switch that used to be spelled out here.
   *
   * Beyond brevity that kills a staleness bug: every shadow dict was hydrated
   * behind an `if (dict && typeof dict === 'object')` guard, so a key that went
   * absent server-side left the last-seen copy in place for the life of the
   * view. A `computed` has no such state.
   */
  private readonly gridIconSizeLeftPref = this.settingsState.perMediaType<string>(
    'grid_icon_size_left',
    this.currentMediaType,
    { fallback: 'M', coerce: coerceNonEmptyString },
  );
  private readonly focusPref: Record<'left' | 'right', PerMediaTypePref<FocusMode>> = {
    left: this.settingsState.perMediaType<FocusMode>('focus_mode_left', this.currentMediaType, {
      fallback: 'click',
      coerce: coerceFocusMode,
    }),
    right: this.settingsState.perMediaType<FocusMode>('focus_mode_right', this.currentMediaType, {
      fallback: 'click',
      coerce: coerceFocusMode,
    }),
  };
  private readonly panelPxPref: Record<'left' | 'right', PerMediaTypePref<number | null>> = {
    left: this.settingsState.perMediaType<number | null>(
      'panel_pct_left',
      this.currentMediaType,
      { fallback: null, coerce: coercePx },
    ),
    right: this.settingsState.perMediaType<number | null>(
      'panel_pct_right',
      this.currentMediaType,
      { fallback: null, coerce: coercePx },
    ),
  };

  /**
   * Template-bound, and `computed` rather than mirrored: under zoneless a
   * binding tracks these directly and repaints on its own (see
   * `docs/FRONTEND.md` section 5), where the plain-field-plus-effect shape they
   * replace needed the effect's write to schedule change detection.
   */
  readonly gridGoalWidthLeft = computed(() =>
    iconSizeToGoalWidth(this.gridIconSizeLeftPref.value()),
  );
  readonly focusModeLeft = this.focusPref.left.value;
  readonly focusModeRight = this.focusPref.right.value;
  leftWidth = 260;
  rightWidth = 300;

  /**
   * The left work queue: the scored ranking with verified items removed. The
   * left panel is the *unverified* pile — once an item is verified it knows
   * its colour and moves to the right, so it drops off the left (and out of
   * the stripe).  A `computed` over the sort ranking + the verified set, so it
   * recomputes only when one of those signals changes (not every change-detection
   * cycle) and the memoised identity keeps the media-list / stripe from
   * rebuilding needlessly.  Fed to both the media-list and the stripe so their
   * index spaces stay aligned for stripe-click navigation.
   */
  readonly unverifiedSortOrder = computed<SortedItem[] | null>(() => {
    const order = this.sortState.sortOrder;
    const verified = this.voteState.verifiedIds;
    return order && verified.size > 0 ? order.filter((item) => !verified.has(item.id)) : order;
  });
  /**
   * How many unverified items sit on each face of the cutoff: the right
   * panel's *Unverified Good* / *Unverified Bad* notes, and with the verified
   * piles the size of the sets its actions take. Counted over the frozen
   * ranking and the live cutoff, as {@link unverifiedGoodIds} scopes them:
   * Find reads only the verified votes (#5115), so the presumptions these
   * used to be counted from never reach the client.
   */
  readonly unverifiedCounts = computed(() => {
    const order = this.sortState.sortOrder;
    const threshold = this.sortState.threshold;
    let good = 0;
    let bad = 0;
    if (order && threshold != null) {
      const verified = this.voteState.verifiedIds;
      for (const item of order) {
        if (verified.has(item.id)) continue;
        if (item.score >= threshold) good++;
        else bad++;
      }
    }
    return { good, bad };
  });
  /**
   * Stable empty vote sets handed to the left panel in Find mode: the left
   * shows only unverified items, which carry no colour, so the media-list and
   * stripe must never paint green/red there.  A shared frozen reference keeps
   * the inputs identity-stable across change detection.
   */
  readonly noVotes: Set<number> = new Set();
  /** Export modal visibility + the label filter it opens on. */
  showExport = false;
  exportFilter: LabelFilter = 'good';
  /**
   * The Find view's tab (#4524): **Autopilot**, the Tune autopilot (the phase
   * panel on the left, the current pick in the centre, the result on the
   * right), or **Review**, today's Find in full (the ranked work queue, the
   * boundary walk, the two piles). Train's Autopilot / Manual split applied to
   * Tune: the guided flow is the default, the open one a tab away.
   */
  readonly findTab = signal<'autopilot' | 'review'>('autopilot');
  /** Toasty's hint under the Review tab (#4807): the tab is open, the list is
   *  scored, and nothing has been checked yet; the first check ends it. */
  readonly reviewHint = computed(
    () => this.findTab() === 'review' && !this.sortState.sortBusy && this.voteState.verifiedIds.size === 0,
  );
  /**
   * The test's pick on screen, for the centre panel (#5502): the round's pick
   * waiting for a vote, or the one a ↓ walk stands on. Null when there is no
   * pick to vote, and the stage (the verdict, or a word on what it waits for)
   * takes the pane.
   */
  readonly testPick = computed<Media | null>(() => {
    const id = this.lineTest.currentId();
    if (id === null) return null;
    // Read the cache's version so a batch arriving repaints the viewer.
    this.metadataCache.version();
    return this.mediaState.getMedia(id);
  });
  /** Toasty's hint over Good / Bad (#4807): the test's first pick, before any vote. */
  readonly testVoteHint = computed<VoteHintId | null>(() =>
    this.lineTest.running() && (this.lineTest.test()?.labelled ?? 0) === 0 && this.lineTest.votes().size === 0
      ? 'test-vote'
      : null,
  );
  /**
   * The detector is a received, read-only copy (#5721). Tune works on it as on
   * any other (its line and test verdicts are the user's own), except Add
   * Corrections, which writes its labelset and is off; the server's 409
   * `detector_read_only` stays the backstop.
   */
  readonly readOnly = this.activeDetector.readOnly;
  /** The server's Autopilot-only lock (#4666): Tune shows no Review tab. */
  readonly autopilotOnly = computed(() => this.settingsState.settingsSignal()?.autopilot_only === true);
  /**
   * The balance control's state line (the owner's choice): this corpus's test
   * result, or *untested*, never Train's check range. The kept count is the
   * line's over the ranking on screen.
   */
  readonly balanceLineState = computed(() =>
    testLineState(this.lineTest.response(), this.sortState.sortOrder ? this.sortState.aboveThreshold : null),
  );
  /**
   * Which detector the last scoring pass was given (#4643): under the label
   * quota a typed-query detector's own query (#4758) or the Goods' centroid,
   * which the left panel says, with the labels it still owes. Null before a
   * pass, or while one runs.
   */
  readonly labelQuota = signal<LabelQuota | null>(null);
  readonly detectorNote = computed(() => quotaNote(this.labelQuota()));
  /** Bumped when the session's checks changed under a finished test, so the result pane re-reads them. */
  readonly resultRefresh = signal(0);

  /**
   * The side panels' folds (#4673). The left folds on the Autopilot tab only:
   * Review is driven from its list. The right folds on both tabs, but a
   * verdict opens it on its own (the numbers behind the stage's verdict)
   * until the user folds it again; that is this test's, so the saved setting
   * is not touched by it.
   */
  readonly leftCollapsed = computed(() => this.panelHide.left() && this.findTab() === 'autopilot');
  private readonly verdictShown = computed(() => this.findTab() === 'autopilot' && this.lineTest.phase() === 'done');
  /** The user folded the verdict's pane; cleared when the test leaves Done. */
  private readonly verdictFolded = signal(false);
  readonly rightCollapsed = computed(
    () => this.panelHide.right() && !(this.verdictShown() && !this.verdictFolded()),
  );
  /** A folded side's strip, in px; the `.layout--*-collapsed` rules in the SCSS match it. */
  private readonly COLLAPSED_WIDTH = 48;

  private readonly LEFT_MIN = 180;
  private readonly RIGHT_MIN = 150;
  private readonly CENTER_MIN = 100;
  private readonly DIVIDER_TOTAL = 16; // 2 × 8px dividers
  private readonly destroyRef = inject(DestroyRef);
  /**
   * Balances (betas) awaiting their `POST /api/balance` (#4413), funnelled
   * through a single debounced `switchMap` pipeline (wired in the constructor).
   *
   * The picker emits on every `change`, so a quick walk through the balances
   * would put several POSTs in flight at once, each installing its own
   * threshold on arrival: a slow response for a balance the user had already
   * moved past landed *last* and overwrote the newer threshold, snapping the
   * green/red line (and the left/right vote split) back to a balance that was
   * no longer selected — and leaving it there, since nothing re-reconciles
   * until the next pick.  This is the same out-of-order hazard
   * `VoteStateService.votesSeq` closes for `/api/votes`.  Debouncing means only
   * the balance the user settled on is sent, and `switchMap` cancels any
   * request they moved past, so the newest POST is both the last one the
   * server sees (keeping the persisted per-detector balance in step with the
   * picker) and the only response that can install a threshold.
   */
  private readonly betaRequests$ = new Subject<number>();
  private dragging = false;
  private draggingRight = false;
  private boundMouseMove = this.onMouseMove.bind(this);
  private boundMouseUp = this.onMouseUp.bind(this);
  private boundRightMouseMove = this.onRightMouseMove.bind(this);
  private boundRightMouseUp = this.onRightMouseUp.bind(this);

  constructor() {
    // The Autopilot-only lock can land after the user reached Review (settings
    // still loading on a deep link): the tab bar is gone, so bring them back.
    effect(() => {
      if (this.autopilotOnly() && untracked(this.findTab) === 'review') {
        untracked(() => this.onFindTabChange('autopilot'));
      }
    });

    // The one place `POST /api/balance` is issued from — see
    // {@link betaRequests$} for why the picker is funnelled through it.
    this.betaRequests$
      .pipe(
        // `timer` + `switchMap` rather than `debounceTime`: it debounces the
        // same way (a newer value restarts the wait and cancels the request the
        // user moved past) while putting the *whole* chain, settle window
        // included, inside the pair scope below — so a pick followed straight
        // away by a dataset/detector switch cannot fire its POST into the new
        // pair's context.
        switchMap((value) =>
          timer(BALANCE_POST_DEBOUNCE_MS).pipe(
            switchMap(() => this.sortingApi.setBalance(value)),
            // Pair-scoped like every other threshold write: a response landing
            // after a switch must not install the old pair's cutoff into the
            // new context (see `PairScopeService`).
            this.pairScope.scoped(),
            // A failed POST just leaves the line where it was. Swallow it
            // inside the inner observable so the error can't tear down the
            // long-lived outer pipeline and silence every later pick.
            catchError(() => EMPTY),
          ),
        ),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe((resp) => {
        // The response is the balance's state and the line it draws, in one:
        // the line always keeps a set, checked or not (#4272, #4413).
        if (resp.threshold != null && this.sortState.sortOrder) {
          // The same ranking under a new line: it keeps its token.
          this.sortState.setSortResults(
            this.sortState.sortOrder,
            resp.threshold,
            lineBalanceFrom(resp),
            this.sortState.sortToken,
          );
        }
        // The server re-thresholded the unverified items over the frozen
        // scores; pull the new good/bad split back for the left/right panes.
        this.voteState.loadVotes();
        // A finished test measured the line as it was: the server now reports it moved.
        if (this.lineTest.test()) this.lineTest.load();
      });

    // The icon size and the two focus modes are `computed`s now, so nothing has
    // to be re-derived here — but the saved panel widths are applied to plain
    // fields and a CSS variable, so that write still needs a trigger. Reading
    // the two resolved widths is it: they change when settings land and again
    // on a media-type switch, which is exactly when the widths must be reapplied.
    effect(() => {
      const left = this.panelPxPref.left.value();
      const right = this.panelPxPref.right.value();
      if (left == null && right == null) return;
      this.applyPanelPx();
    });

    // A centre panel comes and goes with the tab and the test (#4524): Review
    // has one, and Autopilot has one while there is a pick to vote (#5502),
    // the stage taking the pane otherwise. Each new one needs its `init`: its
    // settings, the shortcuts, its keyboard subscription. Only the one the
    // view opened with used to get it, and Tune opens on Autopilot, where
    // there was none (#4555). A tick later, as the view-init call this replaces did, and only
    // if a switch back has not torn it down by then, nor the view gone: a
    // destroyed view's `centerPanel()` still names its last panel, whose
    // `init` would start the shortcuts with nothing left to stop them.
    effect((onCleanup) => {
      const panel = this.centerPanel();
      if (!panel) return;
      const timer = setTimeout(() => {
        if (this.centerPanel() === panel) panel.init();
      });
      onCleanup(() => clearTimeout(timer));
    });

    effect(() => {
      const medias = this.mediaState.mediasSignal();
      if (medias.length > 0) {
        this.currentMediaType.set(medias[0].media_type);
      }
    });

    // The next verdict opens the result pane again (see `rightCollapsed`).
    effect(() => {
      if (this.lineTest.phase() !== 'done') this.verdictFolded.set(false);
    });

    // The server dropped the Find pass the test needs (#5730): score again.
    this.lineTest.passLost$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((lost) => this.onPassLost(lost));
    // A test started on the new pass: a later loss is news again.
    effect(() => {
      if (this.lineTest.test()) this.rescoringLostPass = false;
    });

    // Warm the images the next votes will show while the user is looking at
    // this one (#3896) — the same fix as the Train view's — on whichever tab
    // is up, since each votes through its own queue.
    //
    // On Autopilot that is the test's round (#5099): the centre panel shows
    // the picks one at a time, and without this every pick waited on a fresh
    // download. Tracks the round, its votes and the pick on screen.
    //
    // On Review it is the boundary walk: {@link advanceToBoundary} runs only
    // once the vote POST is back, so without this the next image's fetch
    // starts with somebody waiting on it. Tracks the ranking, the cutoff and
    // the verified set as well as the selection, so a re-score, a balance
    // change or a vote reconciling with the same item on screen retargets the
    // warm instead of leaving it on a stale prediction. `nextFindSide` is a
    // plain field; it only ever changes in the same step that changes the
    // selection, so reading it here is enough.
    effect(() => {
      if (this.findTab() === 'autopilot') {
        const id = this.lineTest.currentId();
        const upcoming = this.lineTest.upcoming(PREFETCH_DEPTH);
        untracked(() => this.warmUpcomingImages(id, upcoming));
        return;
      }
      const id = this.mediaState.selectedId();
      const upcoming = peekBoundaryQueue(
        this.sortState.sortOrder,
        this.sortState.threshold,
        this.voteState.verifiedIds,
        this.nextFindSide,
        id,
        PREFETCH_DEPTH,
      );
      untracked(() => this.warmUpcomingImages(id, upcoming));
    });
    this.destroyRef.onDestroy(() => this.mediaPrefetch.clear());
  }

  ngOnInit(): void {
    this.layoutRef().nativeElement.style.setProperty('--left-width', `${this.leftWidth}px`);
    this.layoutRef().nativeElement.style.setProperty('--right-width', `${this.rightWidth}px`);
    // Find mode: an item's good/bad is the detector's presumption until a
    // human verifies it, so the big buttons read neutral and a click verifies
    // (rather than toggling the presumption off).  Cleared in ngOnDestroy.
    this.voteState.setFindMode(true);
    // Find/Train share singleton sub-view state (SortStateService /
    // VoteStateService), so a fresh Dashboard → Find navigation still holds the
    // previous session's ranking and votes.  Against a *smaller* dataset that
    // stale ranking briefly renders ids that only existed in the prior dataset,
    // firing a storm of image 404s.  Reset it here — the same clear the pair
    // switch runs — but NOT when returning from the Browser, where the
    // preserved ranking + verifications are exactly what we want to keep (see
    // the runFindLabel guard below).
    const returningFromBrowse = this.browseSubset.consumeReturningToFind();
    if (!returningFromBrowse) {
      this.pairScope.clearPairState();
      this.lineTest.clear();
    } else {
      // The test the server holds survives the trip to the Browser, as the
      // ranking and the verifications do.
      this.lineTest.load();
    }
    this.mediaState.loadMedias();
    // Read once here, and polled while the Review tab shows them (see
    // `syncPiles`). The view's, not the right panel's: that one unmounts
    // while it is folded (#4673). Stopped in `ngOnDestroy`.
    this.voteState.loadVotes();
    this.syncPiles();
    // The left work queue (ranking minus verified items) is the
    // `unverifiedSortOrder` computed, which tracks sortOrder + verifiedIds.
    this.loadSettings();
    this.pairScope.loadDatasetName();

    // When medias arrive, the media-type sync runs from a constructor effect
    // on `mediaState.mediasSignal()`.

    // Run find-label to score and label all medias — unless we're returning
    // from the Browser after verifying a selection there. In that case the
    // backend vote lists already reflect the verified items (now Verified
    // Good/Bad), and the loadVotes() above refreshes them; re-running find here
    // would re-score with the unchanged model and could re-promote those items,
    // undoing the verification. Keep the verifications instead.
    this.pairScope.seedBeta();

    if (!returningFromBrowse) {
      this.runFindLabel();
    }

    // Reload + rescore when the active pair changes via the top-bar
    // switcher or a route-param swap (`/tune/:ds/:det` → `/tune/:ds2/:det2`).
    // Skip the first emission (ngOnInit already triggered the initial
    // loads + runFindLabel call above).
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
  }

  private reloadForNewPair(): void {
    // Supersede → clear → reload, in that order and enforced there; see
    // `PairScopeService.resetForNewPair`. Find has nothing to quiesce: its
    // scoring subscription carries a `finalize` that resets the busy flag and
    // the progress poll as part of the teardown above.
    this.pairScope.resetForNewPair();
    this.lineTest.clear();
    this.voteState.loadVotes();
    this.runFindLabel();
  }

  ngOnDestroy(): void {
    this.sortState.stopFindProgressTracking();
    // `pairScope` is component-provided, so Angular fires its scope on destroy.
    this.betaRequests$.complete();
    this.voteState.setFindMode(false);
    this.voteState.stopPolling();
    // Stop waiting on a map build if the user left Find some other way (the
    // top bar, a context switch) — nothing should yank them into the browse
    // view from a screen they already walked away from. A no-op on the
    // handoff itself, which clears the wait before it navigates.
    this.browsePrep.cancel();
    document.removeEventListener('mousemove', this.boundMouseMove);
    document.removeEventListener('mouseup', this.boundMouseUp);
    document.removeEventListener('mousemove', this.boundRightMouseMove);
    document.removeEventListener('mouseup', this.boundRightMouseUp);
  }

  // --- Find-label scoring ---

  /**
   * Whether Find is parked behind a wait overlay — either the detector scoring
   * run or a Browse map build. Both block the three panels the same way, so
   * every `[disabled]` binding reads this rather than one specific wait.
   */
  get waiting(): boolean {
    return this.sortState.sortBusy || this.browsePrep.preparing();
  }

  /** Unified bar state for the scoring overlay: prefers the whole-job
   *  ``overall`` fraction so the bar fills once across all Find phases. */
  get sortBar(): ProgressBarState {
    return progressBarState({
      current: this.sortState.sortProgress,
      total: this.sortState.sortProgressTotal,
      overall: this.sortState.sortOverall,
      overall_step_end: this.sortState.sortStepEnd,
    });
  }

  /** Overall ETA chip for the scoring overlay (empty when unavailable). */
  get sortEta(): string {
    return formatEta(this.sortState.sortEtaSeconds);
  }

  private runFindLabel(): void {
    const modelId = this.activeContext.modelId;
    if (!modelId) return;

    this.sortState.setSortBusy(true);
    this.sortState.setSortStatus('Scoring with detector…');
    this.sortState.setSortProgress(0, 0);
    this.labelQuota.set(null);

    // Start polling for progress concurrently
    this.sortState.startFindProgressTracking();

    const modelName = this.activeDetector.detectorName() || 'Detector';
    this.detectorsFindApi.findLabel({ detector_id: modelId })
      .pipe(
        // Pair-scoped, NOT lifetime-scoped: scoring runs for minutes, so a pair
        // switch mid-run must kill this subscription before its response can
        // rank the new pair with the old pair's scores (see `PairScopeService`).
        this.pairScope.scoped(),
        finalize(() => {
          this.sortState.stopFindProgressTracking();
          this.sortState.setSortBusy(false);
        }),
      )
      .subscribe({
        next: (response: any) => {
          const sorted = response.results.map((r: any) => ({ id: r.id, score: r.score, bestRegion: r.best_region }));
          const threshold = response.threshold;
          // Set sort results for stripe display. The threshold is the last item
          // of the set the balance keeps, and the balance's state rides with
          // it (#4272, #4413).
          this.sortState.setSortResults(sorted, threshold, lineBalanceFrom(response.balance), response.sort_token ?? null);
          this.labelQuota.set(response.label_quota ?? null);
          this.sortState.setLoadSortLabel(modelName);
          this.sortState.setSortStatus('');
          this.sortState.setSortProgress(0, 0);
          // Seed the centre on the marginal positive (lowest item ≥ cutoff):
          // a fresh score restarts the boundary walk on the `above` side, so
          // the seed and the first auto-advance unify on the same item.
          this.queueEmptyNotified = false;
          this.nextFindSide = 'above';
          this.advanceToBoundary();
          // Reload votes to reflect newly applied labels
          this.voteState.loadVotes();
          // Score is done: the Tune autopilot takes over on its tab. The pass
          // is no longer busy, but `finalize` only says so after this handler
          // returns, and the start refuses a busy pass, so say it here first
          // (#4555).
          this.sortState.setSortBusy(false);
          this.startTestIfDue();
        },
        error: (err: any) => {
          // Extract the server error message so the user sees why scoring failed
          const body = err?.error;
          const warning = body?.warning || body?.error || 'Scoring failed';
          this.sortState.setSortStatus(warning);
          this.sortState.setSortProgress(0, 0);
        },
      });
  }

  // --- Divider drag ---

  onDividerMouseDown(event: MouseEvent): void {
    event.preventDefault();
    this.dragging = true;
    this.ngZone.runOutsideAngular(() => {
      document.addEventListener('mousemove', this.boundMouseMove);
      document.addEventListener('mouseup', this.boundMouseUp);
    });
  }

  private onMouseMove(event: MouseEvent): void {
    if (!this.dragging) return;
    const layoutRect = this.layoutRef().nativeElement.getBoundingClientRect();
    let newWidth = event.clientX - layoutRect.left;
    if (!this.dragOpens('left', newWidth)) return;
    const leftMax = layoutRect.width - this.DIVIDER_TOTAL - this.CENTER_MIN - this.rightExtent();
    newWidth = Math.max(this.LEFT_MIN, Math.min(leftMax, newWidth));
    // `leftWidth` is not template-bound — it only drives the `--left-width` CSS
    // custom property set imperatively here — so no CD is needed and the former
    // `ngZone.run` (a zoneless no-op anyway) is dropped.
    this.leftWidth = newWidth;
    this.layoutRef().nativeElement.style.setProperty('--left-width', `${newWidth}px`);
  }

  private onMouseUp(): void {
    this.dragging = false;
    document.removeEventListener('mousemove', this.boundMouseMove);
    document.removeEventListener('mouseup', this.boundMouseUp);
    // Released before the drag opened a folded side: nothing moved.
    if (this.leftCollapsed()) return;
    const leftPanelEl = this.layoutRef().nativeElement.querySelector('vt-left-panel') as HTMLElement | null;
    if (leftPanelEl) {
      const snapped = snapPanelWidthToGridColumns(leftPanelEl, this.leftWidth);
      if (snapped !== null) {
        const leftMax = this.layoutRef().nativeElement.getBoundingClientRect().width - this.DIVIDER_TOTAL - this.CENTER_MIN - this.rightExtent();
        const clamped = Math.max(this.LEFT_MIN, Math.min(leftMax, snapped));
        this.leftWidth = clamped;
        this.layoutRef().nativeElement.style.setProperty('--left-width', `${clamped}px`);
      }
    }
    this.savePanelPx('left');
  }

  // --- Right divider drag ---

  onRightDividerMouseDown(event: MouseEvent): void {
    event.preventDefault();
    this.draggingRight = true;
    this.ngZone.runOutsideAngular(() => {
      document.addEventListener('mousemove', this.boundRightMouseMove);
      document.addEventListener('mouseup', this.boundRightMouseUp);
    });
  }

  private onRightMouseMove(event: MouseEvent): void {
    if (!this.draggingRight) return;
    const layoutRect = this.layoutRef().nativeElement.getBoundingClientRect();
    let newWidth = layoutRect.right - event.clientX;
    if (!this.dragOpens('right', newWidth)) return;
    const rightMax = layoutRect.width - this.DIVIDER_TOTAL - this.CENTER_MIN - this.leftExtent();
    newWidth = Math.max(this.RIGHT_MIN, Math.min(rightMax, newWidth));
    this.rightWidth = newWidth;
    this.layoutRef().nativeElement.style.setProperty('--right-width', `${newWidth}px`);
  }

  private onRightMouseUp(): void {
    this.draggingRight = false;
    document.removeEventListener('mousemove', this.boundRightMouseMove);
    document.removeEventListener('mouseup', this.boundRightMouseUp);
    if (this.rightCollapsed()) return;
    const rightPanelEl = this.layoutRef().nativeElement.querySelector('vt-right-panel') as HTMLElement | null;
    if (rightPanelEl) {
      const snapped = snapPanelWidthToGridColumns(rightPanelEl, this.rightWidth);
      if (snapped !== null) {
        const layoutWidth = this.layoutRef().nativeElement.getBoundingClientRect().width;
        const rightMax = layoutWidth - this.DIVIDER_TOTAL - this.CENTER_MIN - this.leftExtent();
        const clamped = Math.max(this.RIGHT_MIN, Math.min(rightMax, snapped));
        this.rightWidth = clamped;
        this.layoutRef().nativeElement.style.setProperty('--right-width', `${clamped}px`);
      }
    }
    this.savePanelPx('right');
  }

  /** A folded side's divider does nothing until it is dragged out past the
   *  panel's minimum, which opens the side there. False while it stays folded. */
  private dragOpens(side: PanelSide, width: number): boolean {
    if (!(side === 'left' ? this.leftCollapsed() : this.rightCollapsed())) return true;
    if (width < (side === 'left' ? this.LEFT_MIN : this.RIGHT_MIN)) return false;
    this.openPanel(side);
    return true;
  }

  /** The width each side takes in the grid: its strip's while folded. */
  private leftExtent(): number {
    return this.leftCollapsed() ? this.COLLAPSED_WIDTH : this.leftWidth;
  }

  private rightExtent(): number {
    return this.rightCollapsed() ? this.COLLAPSED_WIDTH : this.rightWidth;
  }

  /** Fold or open a side (#4673), remembering it; the open width survives the fold. */
  onTogglePanel(side: PanelSide): void {
    if (side === 'left') {
      this.panelHide.set('left', !this.leftCollapsed());
    } else if (this.rightCollapsed()) {
      this.openPanel('right');
    } else {
      this.verdictFolded.set(true);
      this.panelHide.set('right', true);
    }
  }

  private openPanel(side: PanelSide): void {
    if (side === 'right') this.verdictFolded.set(false);
    this.panelHide.set(side, false);
  }

  // --- Data loading ---

  private loadSettings(): void {
    this.settingsState.load();
  }

  // --- Media selection ---

  onMediaSelect(id: number): void {
    this.pickedWhileDone.set(id);
    this.mediaState.selectMedia(id);
  }

  /**
   * Down / Up from the centre pane (#4032).
   *
   * `back` walks the trail of items already voted on, one press per step, and
   * counts as an explicit pick (so the "all items reviewed" pane gets out of
   * the way, exactly as clicking the item in the verified pile would).
   * `forward` is the user saying they are done looking back: it returns them to
   * the item the walk started from (#4306), or — with no walk to end — takes
   * the same boundary walk a vote makes and releases that pick.
   *
   * While the "all items reviewed" pane is up the user is standing on no item,
   * so the walk records `null` as its start and `forward` from it lands back
   * on the pane — see `LabelViewComponent.onNavigate`.
   */
  onNavigate(direction: NavDirection): void {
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
    this.advanceToBoundary();
  }

  /**
   * Balance change in Find (#4413): a pure cutoff move, **no retrain**. The
   * model and every item's frozen score are balance-independent, so the
   * balance only moves the green/red line over the cached scores. POST
   * /api/balance moves the line to the set the new balance keeps and
   * re-splits the *unverified* items server-side (verified items hold). We
   * reconcile the new line and its state, and the re-split votes, on the
   * cheap response — there is no scoring spinner.
   *
   * The picker moves at once; the round trip is deferred to the debounced
   * {@link betaRequests$} pipeline, which is what keeps a superseded
   * response from installing a threshold the user has already moved past.
   */
  onBetaChange(value: number): void {
    if (this.sortState.sortBusy) return;
    // Frozen within a test phase (#4524): moving the line would move the bands
    // under the picks. Live between phases: before a test, and after Done.
    if (this.lineTest.locked()) return;
    this.sortState.setBeta(value);
    this.betaRequests$.next(value);
  }

  onHoverVote(event: { id: number; vote: 'good' | 'bad' }): void {
    if (this.sortState.sortBusy) return;
    const m = this.mediaState.getMedia(event.id);
    const name = m?.filename || m?.origin_name || `#${event.id}`;
    this.voteState
      // Find is its own surfacing flow: the item was put here by a scoring
      // pass, not by the Train window's sort.
      .submitToggleVoteAndRecord(event.id, event.vote, name, null, 'find_verify')
      .pipe(this.pairScope.scoped())
      .subscribe({
        next: () => {
          this.onMediaVoted(event);
        },
      });
  }

  onMediaVoted(event: { id: number; vote: 'good' | 'bad' }): void {
    // Back to reviewing, so the "all items reviewed" pane is welcome again —
    // see {@link pickedWhileDone}.
    this.pickedWhileDone.set(null);
    // A single-item manual vote (big button or hover) verifies the item: it
    // moves out of the left work queue into the right verified pile. Mirror
    // the server's mark-verified optimistically so the move feels instant —
    // the resulting local polarity (good/bad vs. un-voted) decides verified.
    const verified =
      this.voteState.goodVotes.has(event.id) || this.voteState.badVotes.has(event.id);
    this.voteState.setOptimisticVerified(event.id, verified);
    // No re-read of the piles here (#5099): the vote POST's reply has already
    // set the item's polarity, the line above moves it, and the poll brings
    // the rest. That read once carried every item's presumed label, which on
    // a large dataset held up the next image (it is the verified scope now,
    // #5115, but a re-read per vote still buys nothing).
    // Auto-advance to the next item on the boundary walk, so "just sit and
    // vote" samples both faces of the cutoff instead of only the positives.
    this.advanceToBoundary();
  }

  /**
   * Select the next item to review by walking *outward from the cutoff*,
   * alternating sides: the nearest unverified item above the line, then the
   * nearest below, then the next above, and so on. "Just sit and vote" then
   * samples both faces of the decision boundary — the marginal positives the
   * detector barely accepted and the marginal negatives it barely rejected —
   * rather than only marching up the positive pile (the old marginal-positive
   * order). A fresh score resets {@link nextFindSide} to `'above'`, so the
   * initial seed in {@link runFindLabel} still lands on the marginal positive.
   *
   * The queue is empty only when no unverified item remains on *either* side;
   * that is the done state.
   */
  private advanceToBoundary(): void {
    const order = this.sortState.sortOrder;
    const threshold = this.sortState.threshold;
    if (!order || threshold == null) return;
    const verified = this.voteState.verifiedIds;
    const pick = pickBoundaryNext(order, threshold, (id) => verified.has(id), this.nextFindSide);
    const target = pick?.id ?? null;
    const took = pick?.took ?? null;
    if (target != null && took != null) {
      // Flip so the next advance samples the opposite face of the boundary.
      this.nextFindSide = took === 'above' ? 'below' : 'above';
      this.queueEmptyNotified = false;
      this.mediaState.selectMedia(target);
    } else if (!this.queueEmptyNotified) {
      this.queueEmptyNotified = true;
      this.toast.success({
        message: 'All items reviewed',
        detail: 'Every item on both sides of the cutoff has been verified. Read the test result on the Autopilot tab, or Export your results.',
        dedupKey: 'find-queue-empty',
      });
    }
  }

  /**
   * Which face of the cutoff {@link advanceToBoundary} serves next. Starts on
   * `'above'` (so the seed is the marginal positive) and flips after each pick,
   * alternating above/below as the user votes down the boundary.
   */
  private nextFindSide: FindSide = 'above';

  private queueEmptyNotified = false;

  /**
   * True when {@link advanceToBoundary} has nowhere left to go: every row in
   * the scored window is verified, on both faces of the cutoff.
   *
   * The toast that fires on reaching this state says so once and then scrolls
   * away; the centre pane needs to keep saying it, because the vote-swipe
   * animation pins the outgoing media node off-screen until a new item replaces
   * it and here nothing ever does — leaving a blank pane with the item still
   * selected, so the viewer's own empty state never fires (#3887).
   *
   * Derived rather than latched alongside {@link queueEmptyNotified} so an undo
   * un-verifies a row and puts the user straight back to work. False before a
   * score has landed: that is the placeholder state, not an exhausted one.
   */
  /**
   * The item the user picked by hand while the "all items reviewed" pane was
   * up, or `null`. The pane replaces the viewer, so without this it swallows
   * every click in the work queue and in the verified piles; an explicit pick
   * wins over a message about the queue.
   *
   * Stored as the id rather than as a flag so it expires on its own — see
   * `LabelViewComponent.pickedWhileDone`, which is the same mechanism.
   */
  private readonly pickedWhileDone = signal<number | null>(null);

  /** {@link queueEmpty}, unless the user has picked an item to look at. Both
   *  ids being `null` is not a pick: that is the fresh-entry state. */
  readonly centreExhausted = computed(() => {
    if (!this.queueEmpty()) return false;
    const picked = this.pickedWhileDone();
    return !(picked !== null && this.mediaState.selectedId() === picked);
  });

  readonly queueEmpty = computed(() => {
    const order = this.sortState.sortOrder;
    if (!order || order.length === 0 || this.sortState.threshold == null) return false;
    const verified = this.voteState.verifiedIds;
    return !order.some((item) => !verified.has(item.id));
  });

  // --- The Tune autopilot (#4524) ---

  /** The user picked a Find tab. Entering Autopilot with no test yet starts one, once the pass has landed. */
  onFindTabChange(tab: 'autopilot' | 'review'): void {
    this.findTab.set(tab);
    this.syncPiles();
    this.startTestIfDue();
  }

  /**
   * Poll the vote piles (`/api/votes`) while the Review tab is up, reading
   * them afresh as it opens, and stop while it is not (#5099). Only Review
   * shows them. The read was every item's presumed label then, megabytes on
   * a large dataset that every test vote fetched twice over, racing the next
   * pick's image; Find reads the verified scope now (#5115), a few KB, but
   * the Autopilot tab still has no use for it. The one-off reads (the view
   * opening, a scoring pass, a balance change, a pair switch) stay on both
   * tabs: the boundary walk seeds off the verified set.
   */
  private syncPiles(): void {
    if (this.findTab() === 'review') {
      this.voteState.loadVotes();
      this.voteState.startPolling();
    } else {
      this.voteState.stopPolling();
    }
  }

  /** Warm the images of the *upcoming* items, keeping *currentId*'s; image media only (see `imageUrlsWhileImages`). */
  private warmUpcomingImages(currentId: number | null, upcoming: number[]): void {
    this.mediaPrefetch.prefetch(
      imageUrlsWhileImages(upcoming, (id) => this.mediaState.getMedia(id)?.media_type, (path) =>
        this.activeContext.mediaUrl(path),
      ),
      currentId === null ? [] : [this.activeContext.mediaUrl(`/api/medias/${currentId}/image`)],
    );
  }

  /** Start the test of the line when the Autopilot tab is up, the pass has landed, and no test exists. */
  private startTestIfDue(): void {
    if (this.findTab() !== 'autopilot' || this.sortState.sortBusy) return;
    if (this.sortState.threshold == null || !this.sortState.sortOrder) return;
    if (this.lineTest.test() || this.lineTest.busy()) return;
    this.lineTest.start();
  }

  /**
   * Set while Tune scores again because the server dropped its pass (#5730),
   * until a test starts on the new one. A second loss in that window stops
   * there, with the stage saying why and offering {@link onScoreAgain},
   * rather than scoring round and round.
   */
  private rescoringLostPass = false;

  /**
   * The server no longer holds the Find pass the test was over (#5730): the
   * detector was used on another dataset, which re-derives its votes there and
   * drops this one's scores. Score again, as opening the view does, and say
   * why; the test starts once the scores are back.
   */
  private onPassLost(lost: LostPass): void {
    // A pass already on its way starts the test when it lands.
    if (this.sortState.sortBusy || this.rescoringLostPass) return;
    const detector = this.activeDetector.detectorName() || 'The detector';
    this.toast.info({
      message: 'Scoring again',
      detail: lost.usedOn
        ? `${detector} was used on "${lost.usedOn}" after Tune scored this dataset, which dropped its scores here. The test starts once they are back.`
        : `${detector}'s scores on this dataset are gone. The test starts once they are back.`,
      dedupKey: 'tune-pass-lost',
    });
    this.onScoreAgain();
  }

  /** Score the dataset again and start the test on the new pass: the stage's way out once a pass is lost twice. */
  onScoreAgain(): void {
    if (this.sortState.sortBusy) return;
    this.rescoringLostPass = true;
    this.lineTest.clear();
    this.runFindLabel();
  }

  /** Test the line as it stands now: the balance moved it since the last test. */
  onTestAgain(): void {
    if (this.sortState.sortBusy) return;
    this.lineTest.start();
  }

  /**
   * The verdict's reason to exist: put the detector on the AutoFind list, so
   * every dataset it runs over ships its matches unchecked at this balance,
   * and head to the Dashboard, where the AutoFind tab reads the result. A
   * user's first AutoFind detector asks where its results should go (#5344).
   */
  onMoveToAutoFind(): void {
    const modelId = this.activeContext.modelId;
    if (!modelId) return;
    const name = this.activeDetector.detectorName() || 'The detector';
    this.detectorsRegistryApi
      .setAutofind(modelId, true)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: () => {
          this.toast.success({
            message: `${name} is on AutoFind`,
            detail: 'It runs over every dataset you import or run it on, and ships its matches at this balance.',
            dedupKey: 'find-move-to-autofind',
          });
          void this.router.navigate(['/dashboard']);
          void this.autofindSetup.offerAfterMove({ id: modelId, name });
        },
        error: (err: { error?: { message?: string } }) => {
          this.toast.error({ message: err?.error?.message || 'Could not move the detector to AutoFind', dedupKey: 'find-move-to-autofind-error' });
        },
      });
  }

  /** Lean the Threshold to a preset the verdict priced: the same balance pick the control makes. */
  onLean(beta: number): void {
    this.onBetaChange(beta);
  }

  /**
   * Fold the corrections (items whose adopted label differs from the detector's
   * original call) into the active detector's labelset for future use. The
   * current Find session stays frozen — its scores, queue, votes, and test result keep
   * showing the detector version that produced them — so the only visible effect
   * is the test result being flagged out of date. The retrained detector applies the
   * next time the dataset is scored.
   */
  onAddCorrections(): void {
    if (this.sortState.sortBusy || this.readOnly()) return;
    this.dialog
      .confirmDestructive(
        'Add your corrections to this detector?',
        "Every item you changed from the detector's call is added to its labelset, so the detector learns from them next time you score.\n" +
          'Your current results and the test result stay as they are — the result will be marked out of date — and nothing is re-scored now.',
        'Add Corrections',
      )
      .then((ok) => {
        if (!ok) return;
        this.detectorsFindApi
          .addCorrectionsToDetector()
          .pipe(takeUntilDestroyed(this.destroyRef))
          .subscribe({
            next: (resp) => {
              if (resp.corrections_added === 0) {
                this.toast.success({
                  message: 'No corrections to add',
                  detail: "Every item still matches the detector's original call.",
                  dedupKey: 'find-corrections-none',
                });
                return;
              }
              this.toast.success({
                message: `Added ${resp.corrections_added} correction${resp.corrections_added === 1 ? '' : 's'} to the detector`,
                detail: `The detector now has ${resp.num_labels} label${resp.num_labels === 1 ? '' : 's'} and will use them next time you score. Your current results stay put; the test result is now marked out of date.`,
                dedupKey: 'find-corrections-added',
              });
              // The detector has now seen the test set: the result reads stale.
              this.resultRefresh.update((n) => n + 1);
              if (this.lineTest.test()) this.lineTest.load();
            },
            error: (err: { error?: { message?: string; error?: string } }) => {
              const body = err?.error;
              const message = body?.message || body?.error || 'Failed to add corrections';
              this.toast.error({ message, dedupKey: 'find-corrections-error' });
            },
          });
      });
  }

  /** Open the export modal pre-set to a label filter (good / bad / unverified). */
  onExportRequest(filter: LabelFilter): void {
    this.exportFilter = filter;
    this.showExport = true;
  }

  /**
   * Ids of the unverified positives: the above-cutoff items the human hasn't
   * acted on yet. The left work-queue actions (Browse / To Dataset / Export)
   * all scope over exactly this set, as opposed to the right panel's
   * full-good-set actions.
   *
   * Derived from the *frozen scores + current cutoff* (`sortOrder` + `threshold`)
   * rather than the `goodVotes` signal, because those two move **synchronously**
   * when the balance does ({@link betaRequests$} sets them on the
   * POST response), whereas `goodVotes` only catches up on the follow-up
   * `loadVotes()` GET. Reading `goodVotes` here let a Browse fired right after a
   * balance change pick up the *previous* cutoff's positives (the stale-superset bug);
   * scoring against the live cutoff keeps Browse in lock-step with the green
   * line the user sees. Empty before a scoring pass: Find reads only the
   * verified votes (#5115), so there are no presumptions to fall back on.
   */
  private unverifiedGoodIds(): number[] {
    const verified = this.voteState.verifiedIds;
    const order = this.sortState.sortOrder;
    const threshold = this.sortState.threshold;
    if (!order || threshold == null) return [];
    return order
      .filter((item) => item.score >= threshold && !verified.has(item.id))
      .map((item) => item.id);
  }

  /**
   * The full positive set of this Find run: every verified-good item (pinned by
   * the human, wherever its score lands) plus the unverified positives (above
   * the live cutoff). The unverified half rides {@link unverifiedGoodIds}, so it
   * tracks the cutoff synchronously and never lags a balance change; the verified half is
   * cutoff-independent and read straight off the votes.
   */
  private goodIds(): number[] {
    const verified = this.voteState.verifiedIds;
    const verifiedGood = Array.from(this.voteState.goodVotes).filter((id) => verified.has(id));
    return [...verifiedGood, ...this.unverifiedGoodIds()];
  }

  /**
   * Browse the full positive set of this Find run (verified + unverified good)
   * as their own UMAP projection. Right-panel action; the left panel's Browse
   * scopes to the unverified positives instead ({@link onBrowseUnverified}).
   */
  onBrowse(): void {
    this.browseIds(this.goodIds());
  }

  /**
   * Browse only the unverified positives (above the cutoff, not yet acted on).
   * Verifying a selection in the browse drops it from the canvas — it's no
   * longer unverified. Left-panel work-queue action.
   */
  onBrowseUnverified(): void {
    this.browseIds(this.unverifiedGoodIds());
  }

  /**
   * Build the map for *ids* — a UMAP fit over just those items — behind Find's
   * wait overlay, and hand off to `/browse/:datasetId?subset=1` only once it's
   * ready. The fit can run for minutes on a large positive set, so it happens
   * *here*, where the user has a progress bar and a Cancel, rather than in the
   * browse view, which has nothing to draw until the layout lands.
   */
  private browseIds(ids: number[]): void {
    this.browsePrep.start(this.activeContext.datasetId, ids);
  }

  /**
   * Promote the full Goods pile (verified + unverified) into its own saved
   * dataset. Right-panel action; the left panel promotes the unverified
   * positives instead ({@link onToDatasetUnverified}).
   */
  onToDataset(): void {
    this.toDatasetFromIds(this.goodIds());
  }

  /** Promote only the unverified positives into their own dataset. */
  onToDatasetUnverified(): void {
    this.toDatasetFromIds(this.unverifiedGoodIds());
  }

  /**
   * Promote *ids* into their own saved dataset. The promoted items keep their
   * origins and embeddings; the new dataset gets a fresh created date but
   * inherits this dataset's death date. We prompt for a name (prefilled
   * "<dataset> <detector> Results"), then kick off the background promote
   * task; progress shows on the Datasets dashboard's loading rows, and we
   * confirm with a toast once the task settles (staying in Find). A failed
   * task is toasted globally by the SSE error router, so the completion
   * callback only fires on success.
   */
  private toDatasetFromIds(ids: number[]): void {
    if (ids.length === 0) return;
    const detectorName = this.activeDetector.detectorName() || 'Detector';
    const base = [this.pairScope.datasetName(), detectorName, 'Results'].filter((s) => !!s).join(' ');

    this.dialog.prompt('Name the new dataset', base).then((name) => {
      const trimmed = (name ?? '').trim();
      if (!trimmed) return;
      this.datasetsCrudApi
        .promote(trimmed, ids)
        .pipe(takeUntilDestroyed(this.destroyRef))
        .subscribe({
          next: (res) => {
            this.loadingTasksSvc.startProgressPolling(res.task_id, () => {
              this.toast.success({
                message: `Created dataset "${trimmed}"`,
                detail: `${ids.length} item${ids.length === 1 ? '' : 's'} promoted. Find it in the Datasets dashboard.`,
              });
            });
          },
        });
    });
  }

  /** Cancel the find-label scoring run; the HTTP request will surface
   *  a cancelled status via its progress channel and the finalize() in
   *  runFindLabel() takes care of clearing sortBusy. */
  onSortCancel(): void {
    this.detectorsFindApi.cancelFind().pipe(takeUntilDestroyed(this.destroyRef)).subscribe();
  }

  // --- Panel percentage helpers ---

  private savePanelPx(side: 'left' | 'right'): void {
    this.panelPxPref[side].set(side === 'left' ? this.leftWidth : this.rightWidth)?.subscribe();
  }

  /** Apply the widths saved for the active media type, clamped to the layout. */
  private applyPanelPx(): void {
    const layoutWidth = this.layoutRef().nativeElement.getBoundingClientRect().width || 1200;
    const leftPx = this.panelPxPref.left.value();
    if (leftPx != null) {
      const leftMax = layoutWidth - this.DIVIDER_TOTAL - this.CENTER_MIN - this.rightExtent();
      this.leftWidth = Math.max(this.LEFT_MIN, Math.min(leftMax, leftPx));
      this.layoutRef().nativeElement.style.setProperty('--left-width', `${this.leftWidth}px`);
    }
    const rightPx = this.panelPxPref.right.value();
    if (rightPx != null) {
      const rightMax = layoutWidth - this.DIVIDER_TOTAL - this.CENTER_MIN - this.leftExtent();
      this.rightWidth = Math.max(this.RIGHT_MIN, Math.min(rightMax, rightPx));
      this.layoutRef().nativeElement.style.setProperty('--right-width', `${this.rightWidth}px`);
    }
  }
}
