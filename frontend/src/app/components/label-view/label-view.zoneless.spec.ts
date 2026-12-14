import { vi } from 'vitest';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { By } from '@angular/platform-browser';

import { HttpTestingController, TestRequest } from '@angular/common/http/testing';
import { provideRouter } from '@angular/router';
import { Subject } from 'rxjs';

import { LabelViewComponent } from './label-view.component';
import { CenterPanelComponent } from '../center-panel/center-panel.component';
import { LabelSessionService } from '../../services/label-session.service';
import { VoteStateService } from '../../services/vote-state.service';
import { VoteHistoryService } from '../../services/vote-history.service';
import { SortStateService } from '../../services/sort-state.service';
import { SortRunnerService } from '../../services/sort-runner.service';
import { AutopilotStateService, STOP_CAP_VOTES } from '../../services/autopilot-state.service';
import { EmbedderCapabilityService } from '../../services/embedder-capability.service';
import type { EmbedderInfo } from '../../models/api.models';
import type { LabelingStatusResponse } from '../../generated/api-client/models/labeling-status-response';
import { ActiveContextService } from '../../services/active-context.service';
import { ContextSwitchService } from '../../services/context-switch.service';
import { DatasetStateService } from '../../services/dataset-state.service';
import { DetectorSharingFlowsService } from '../../services/detector-sharing-flows.service';
import { ToastService } from '../../services/toast.service';
import { PairRecoveryService } from '../../services/pair-recovery.service';
import { MediaPrefetchService } from '../../services/media-prefetch.service';
import { KeyboardService } from '../../services/keyboard.service';
import { LabelsetStateService } from '../../services/labelset-state.service';
import { MediaTypeCapabilityService } from '../../services/media-type-capability.service';
import type { DetectorLabelView } from '../../generated/api-client/models/detector-label-view';
import { SettingsStateService } from '../../services/settings-state.service';
import { configureZoneless } from '../../testing/zoneless-testbed';
import { settleResource, settleZoneless } from '../../testing/settle-resource';
import { provideHttpTesting } from '../../testing/test-providers';
import { lineBalance, wireBalance } from '../../testing/line-balance';
import { LeftPanelComponent } from '../left-panel/left-panel.component';

/** Both side panels open: the layout these specs were written against. The
 *  folds, and their hidden default, have their own specs (#4673). */
const PANELS_OPEN = { hide_left_panel: false, hide_right_panel: false };

/**
 * Zoneless staleness canary for the label view.
 * Phase 2.4 signalized label-view's subscribe/timer/effect
 * written template-bound state (`datasetName`, `labelingStatus`,
 * `trainableModelName`, the panel widths, the autopilot flags, `showResortPrompt`,
 * `cropPending`) and bridged the still-Observable `SortStateService` /
 * `VoteStateService` channels it binds into signals via `toSignal`.
 *
 * This spec runs under a zoneless `TestBed` and drives the component through the
 * *production channel* — the `/api/dataset/status` HTTP response, handled in an
 * un-bound `.subscribe()` callback — then asserts on the rendered DOM after
 * `settleZoneless()` with NO manual `detectChanges()`. The subscribe write to the
 * `datasetName` signal is the only thing that can schedule CD for that un-bound
 * chain; were it still a plain field, the left panel's `.dataset-name` header
 * would never appear and this assertion would fail.
 */
describe('LabelViewComponent (zoneless dataset-name canary)', () => {
  let fixture: ComponentFixture<LabelViewComponent>;
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await configureZoneless({
      imports: [LabelViewComponent],
      providers: [...provideHttpTesting(), provideRouter([])],
    }).compileComponents();

    fixture = TestBed.createComponent(LabelViewComponent);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    // Destroy first: `fixture.destroy()` runs the component's own `ngOnDestroy`
    // *and* destroys the component-provided `PairScopeService`, which is what
    // cancels the in-flight pair-scoped requests (a bare `ngOnDestroy()` call no
    // longer does). Then drain the timer-driven pollers (labeling-status /
    // votes) and any child-panel reads still in flight; cancelled requests
    // can't be flushed.
    fixture.destroy();
    httpMock.match(() => true).forEach((req) => {
      if (!req.cancelled) req.flush([]);
    });
  });

  // Drain label-view's init loads, holding back only the dataset-status
  // response that is under assertion. The medias/settings reads ride
  // promise-based `rxResource` loaders that issue their GET on a microtask, so
  // we drain with `settleResource()` (macrotask + tick — NOT `whenStable()`,
  // which would deadlock on a loading resource) across a few cycles before any
  // `whenStable()` so every resource is resolved (not loading) by then.
  async function flushInit(): Promise<void> {
    TestBed.tick();
    for (let i = 0; i < 3; i++) {
      await settleResource();
      httpMock.match('/api/medias/ids').forEach((req) =>
        req.flush([{ id: 1, media_type: 'audio' }]),
      );
      // The Train window ends any live Find session before it reads the votes
      // (#3212), so the GET below is only issued once this POST answers.
      httpMock.match('/api/find/end-session').forEach((req) =>
        req.flush({ ok: true, ended: false }),
      );
      httpMock.match('/api/votes').forEach((req) =>
        req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
      );
      httpMock.match('/api/settings').forEach((req) => req.flush({ volume: 0.8, ...PANELS_OPEN }));
      httpMock.match('/api/balance').forEach((req) => req.flush({ beta: 1 }));
      httpMock.match('/api/media-types').forEach((req) => req.flush({ media_types: [] }));
      httpMock.match('/api/embedders').forEach((req) => req.flush([]));
      // Include smart/stable/span: the autopilot panel's ngOnChanges feeds this
      // into AutopilotStateService.updateFromLabelingStatus, which reads them.
      httpMock.match('/api/labeling-status').forEach((req) =>
        req.flush({
          good_count: 0,
          bad_count: 0,
          total_count: 0,
          smart: { status: 'green' },
          stable: { status: 'green' },
          span: { status: 'green' },
        }),
      );
    }
  }

  it('renders the dataset name pushed from the /api/dataset/status subscribe, with no manual detectChanges', async () => {
    await flushInit();
    await settleZoneless(fixture);

    // datasetName starts '' → the left panel's `.dataset-name` node is absent.
    expect(fixture.nativeElement.querySelector('.dataset-name')).toBeNull();

    // Production channel: the un-bound dataset-status subscribe writes the
    // `datasetName` signal.
    httpMock.expectOne('/api/dataset/status').flush({ display_name: 'Canary Dataset' });
    await settleZoneless(fixture);

    // The signal write scheduled CD with no manual pump; the header now reflects
    // it. A plain field would have left this null/empty.
    const nameEl = fixture.nativeElement.querySelector('.dataset-name');
    expect(nameEl).not.toBeNull();
    expect(nameEl!.textContent).toContain('Canary Dataset');
  });

  // #5117: the centre panel starts a tick after the view, and a view torn down
  // inside that tick started the panel it had just destroyed: the shortcuts
  // listened on with no panel to stop them.
  it('starts no centre panel once the view is gone', async () => {
    const start = vi.spyOn(TestBed.inject(KeyboardService), 'start');
    TestBed.tick();
    expect(fixture.componentInstance.centerPanel()).toBeTruthy();
    fixture.destroy();
    await new Promise((resolve) => setTimeout(resolve));
    expect(start).not.toHaveBeenCalled();
  });
});

describe('LabelViewComponent', () => {
  let component: LabelViewComponent;
  let fixture: ComponentFixture<LabelViewComponent>;
  let httpMock: HttpTestingController;
  /** Fired by hand where a test needs "the backend lost the pair and it has
   *  been loaded again" (#5155). */
  let pairReloaded: Subject<void>;

  beforeEach(async () => {
    pairReloaded = new Subject<void>();
    await configureZoneless({
      imports: [LabelViewComponent],
      providers: [
        ...provideHttpTesting(),
        provideRouter([]),
        { provide: PairRecoveryService, useValue: { reloaded$: pairReloaded.asObservable() } },
      ],
    }).compileComponents();

    fixture = TestBed.createComponent(LabelViewComponent);
    component = fixture.componentInstance;
    httpMock = TestBed.inject(HttpTestingController);
  });

  // Flush the HTTP calls that fire synchronously during the first
  // `fixture.detectChanges()`. label-view's ngOnInit loads medias, votes,
  // settings, dataset status, the balance; the left panel loads media-types
  // and embedders. The `/api/labeling-status` and polling `/api/votes`
  // requests are driven by `timer(0, …)`, which only fires on a real macrotask
  // after the synchronous test body returns, so they are NOT flushed here —
  // they are drained by `afterEach`'s catch-all instead.
  function flushInitialRequests(
    votes?: Record<string, unknown>,
    medias: { id: number; media_type: string }[] = [
      { id: 1, media_type: 'audio' },
      { id: 2, media_type: 'audio' },
    ],
  ): void {
    TestBed.tick();
    // The medias and settings reads ride `rxResource`, whose loader runs in a
    // root effect rather than synchronously during `detectChanges()`; tick so
    // the GETs are actually issued before we match them.
    TestBed.tick();
    // /api/medias/ids
    httpMock.match('/api/medias/ids').forEach(req => req.flush(medias));
    // /api/find/end-session (the Train window's hand-off out of a Find
    // session, #3212); loadVotes is chained onto its response, so the GET
    // below only exists after this POST is answered and the tick lands it.
    httpMock.match('/api/find/end-session').forEach(req =>
      req.flush({ ok: true, ended: false }),
    );
    TestBed.tick();
    // /api/votes (label-view loadVotes)
    httpMock.match('/api/votes').forEach(req =>
      req.flush(votes ?? { good: [], bad: [], click_times: {}, learned_scores: {} }),
    );
    // /api/settings. `volume` is a 0-1 fraction: the server clamps it to that
    // range (`settings/models.py`), and the centre panel writes it straight
    // onto `HTMLMediaElement.volume`, which throws on anything outside it.
    httpMock.match('/api/settings').forEach(req =>
      req.flush({ volume: 0.8, ...PANELS_OPEN }),
    );
    // /api/dataset/status
    httpMock.match('/api/dataset/status').forEach(req =>
      req.flush({ display_name: 'Test dataset' }),
    );
    // /api/balance
    httpMock.match('/api/balance').forEach(req =>
      req.flush({ beta: 1 }),
    );
    // /api/media-types (left panel)
    httpMock.match('/api/media-types').forEach(req =>
      req.flush({ media_types: [] }),
    );
    // /api/embedders (left panel)
    httpMock.match('/api/embedders').forEach(req =>
      req.flush([]),
    );
  }

  afterEach(async () => {
    // Destroy first. This runs `ngOnDestroy`, tears down the component view +
    // its child views (no template can be re-checked), disposes the component
    // injector — with the medias/settings rxResource loaders bound to it — and
    // destroys the component-provided `PairScopeService`, whose teardown is
    // what cancels the in-flight pair-scoped requests.
    fixture.destroy();
    // Kill the shared VoteStateService poll explicitly. Under zoneless (no
    // zone.js patching test timers) a leftover `timer(0, N)` poll keeps firing
    // real macrotasks across spec boundaries; once the TestBed injector is reset
    // its next tick issues an HTTP request through a destroyed injector (NG0205).
    TestBed.inject(VoteStateService).stopPolling();
    // Drain any outstanding polling requests from right-panel or label-view
    // (the timer-driven /api/votes and /api/labeling-status pollers, the
    // metadata-batch fetch from selectMedia, plus anything a test left in
    // flight). The destroy above unsubscribed the component's own streams,
    // which cancels their in-flight requests; cancelled requests can't be
    // flushed, so skip them. Flush an empty array so the metadata-batch
    // handler (which iterates the body) doesn't choke on a non-iterable.
    httpMock.match(() => true).forEach(req => {
      if (!req.cancelled) req.flush([]);
    });
    // Drain one macrotask while the TestBed injector is still alive. Without
    // zone.js the framework no longer tracks the app's timers/microtasks, so the
    // SSE pollers' `timer(0, N)` first emissions and root-singleton rxResource
    // reloads fire on a macrotask AFTER this teardown; letting them land now
    // (injector alive, the reset happens in the next spec's beforeEach) turns
    // what would be a post-reset NG0205 into a harmless unflushed request.
    await new Promise<void>((resolve) => setTimeout(resolve));
    httpMock.match(() => true).forEach(req => {
      if (!req.cancelled) req.flush([]);
    });
  });

  it('should create', () => {
    flushInitialRequests();
    expect(component).toBeTruthy();
  });

  it('should load medias on init', async () => {
    flushInitialRequests();
    await settleResource();
    expect(component.mediaState.mediasSignal().length).toBe(2);
  });

  /**
   * #3896: the next image used to be requested only once the vote POST came
   * back. The view now hands the prefetch the next PREFETCH_DEPTH images
   * as soon as an item is on screen — and again whenever the prediction moves
   * with that item still on screen, which is the case a selection-only trigger
   * missed.
   */
  describe('prefetching the next review images (#3896)', () => {
    const images = [1, 2, 3, 4].map((id) => ({ id, media_type: 'image' }));
    const ranking = [
      { id: 1, score: 0.9 },
      { id: 2, score: 0.8 },
      { id: 3, score: 0.7 },
      { id: 4, score: 0.6 },
    ];
    let prefetch: ReturnType<typeof vi.spyOn>;
    const url = (id: number) =>
      TestBed.inject(ActiveContextService).mediaUrl(`/api/medias/${id}/image`);
    const lastCall = () => prefetch.mock.calls[prefetch.mock.calls.length - 1];

    beforeEach(() => {
      prefetch = vi.spyOn(TestBed.inject(MediaPrefetchService), 'prefetch');
    });

    it('warms the next two images, keeping the one on screen', async () => {
      flushInitialRequests(undefined, images);
      await settleResource();
      component.sortState.setSelectMode('top');
      component.sortState.setSortResults(ranking, 0.5);
      component.mediaState.selectMedia(1);
      TestBed.tick();

      expect(lastCall()).toEqual([[url(2), url(3)], [url(1)]]);
    });

    it('retargets when a re-sort lands with the same item on screen', async () => {
      flushInitialRequests(undefined, images);
      await settleResource();
      component.sortState.setSelectMode('top');
      component.sortState.setSortResults(ranking, 0.5);
      component.mediaState.selectMedia(1);
      TestBed.tick();

      // The learned sort scheduled by the previous vote comes back and puts 4
      // next. The selection never moved, which is exactly when a warm keyed on
      // the selection alone kept fetching the old pick.
      component.sortState.setSortResults(
        [ranking[0], ranking[3], ranking[2], ranking[1]],
        0.5,
      );
      TestBed.tick();

      expect(component.mediaState.selectedId()).toBe(1);
      expect(lastCall()).toEqual([[url(4), url(3)], [url(1)]]);
    });

    it('retargets when a vote on an upcoming item lands', async () => {
      flushInitialRequests(undefined, images);
      await settleResource();
      component.sortState.setSelectMode('top');
      component.sortState.setSortResults(ranking, 0.5);
      component.mediaState.selectMedia(1);
      TestBed.tick();

      // Labeled from the side panel, say: it drops out of the queue.
      component.voteState.applyOptimisticState(2, 'bad');
      TestBed.tick();

      expect(lastCall()).toEqual([[url(3), url(4)], [url(1)]]);
    });

    it('warms nothing for non-image media', async () => {
      flushInitialRequests();
      await settleResource();
      component.sortState.setSelectMode('top');
      component.sortState.setSortResults(ranking.slice(0, 2), 0.5);
      component.mediaState.selectMedia(1);
      TestBed.tick();

      expect(lastCall()?.[0]).toEqual([]);
    });
  });

  /**
   * #4028: the centre pane could run out in three more ways than #3887 named,
   * and every one of them left it blank — or, worse, showing "Select a media
   * item to view" when there was nothing left to select.
   *
   * These go through the component rather than the runner because the point is
   * the *wording*: the way out differs per state, and the pane renders one
   * message, so picking the wrong one is the whole bug.
   */
  describe('running out of things to label (#4028)', () => {
    const allLabeled = { good: [1], bad: [2], click_times: {}, learned_scores: {} };
    const pane = () => fixture.nativeElement.querySelector('vt-center-panel .exhausted-pane');

    it('says the dataset is done on a fresh entry to a finished detector', async () => {
      // A fresh entry with no sort to carry over ranks nothing (the default
      // controls are Text with an empty query, #4092), so this is the state the
      // user comes back to: every item labeled, `sortOrder` empty.
      flushInitialRequests(allLabeled);
      await settleResource();

      expect(component.sortState.sortOrder ?? []).toEqual([]);
      // Which is why the #3887 flag cannot cover it.
      expect(component.queueExhausted()).toBe(false);
      expect(component.datasetExhausted()).toBe(true);

      expect(component.exhaustedHeading()).toBe('Nothing left to label');
      // Not credited to Autopilot: its phase machine reaches `exhausted` off
      // the same vote counts whether or not Autopilot is what the user ran.
      expect(component.exhaustedDetail()).toContain('Every item in this dataset is labeled');
      // And not the "pick something" placeholder, which is what used to show.
      expect(pane()).toBeTruthy();
      expect(fixture.nativeElement.querySelector('vt-center-panel .placeholder-pane')).toBeNull();
    });

    it('says the ranking is done, not the dataset, when the window runs out', async () => {
      flushInitialRequests({ good: [1], bad: [], click_times: {}, learned_scores: {} });
      await settleResource();
      component.sortState.setSelectMode('top');
      component.sortState.setSortResults([{ id: 1, score: 0.9 }], 0.5);
      TestBed.tick();

      // Item 2 is still unlabeled — it is just not in the loaded window.
      expect(component.datasetExhausted()).toBe(false);
      expect(component.queueExhausted()).toBe(true);
      expect(component.exhaustedHeading()).toBe('Nothing left in this ranking');
      expect(component.exhaustedDetail()).toContain('Load more results');
    });

    /**
     * The pane replaces the viewer, and its own message sends the user to the
     * side panels to review their labels — so it must not swallow the click
     * that gets them there.
     */
    it('yields to an item the user picks, and comes back on the next vote', async () => {
      flushInitialRequests(allLabeled);
      await settleResource();
      expect(component.centreExhausted()).toBe(true);

      component.onMediaSelect(2);
      TestBed.tick();
      expect(component.centreExhausted()).toBe(false);
      expect(pane()).toBeNull();

      // Voting is going back to labelling, so the message is the point again.
      component.onMediaVoted({ id: 2, vote: 'good' });
      TestBed.tick();
      expect(component.centreExhausted()).toBe(true);
    });

    /**
     * The Autopilot pane used to render *instead of* the centre panel, taking
     * the keyboard handler with it — and undo is the exit from an exhausted
     * queue, so it has to keep working there.
     */
    it('keeps the centre panel mounted when Autopilot reaches its terminal phase', async () => {
      flushInitialRequests(allLabeled);
      await settleResource();
      component.autopilotExhausted.set(true);
      TestBed.tick();

      expect(fixture.nativeElement.querySelector('vt-center-panel')).toBeTruthy();
      expect(component.exhaustedHeading()).toBe('Nothing left to label');
      expect(component.exhaustedDetail()).toContain('Every item in this dataset is labeled');
    });
  });

  /**
   * #4306: `↑` used to re-run the advance, which picks off the *current*
   * ranking — and the item on screen was picked off the one before the re-sort
   * a vote schedules. So `↓` then `↑` routinely landed somewhere new.
   */
  describe('↓ then ↑ (#4306)', () => {
    const allLabeled = { good: [1], bad: [2], click_times: {}, learned_scores: {} };
    const history = () => TestBed.inject(VoteHistoryService);

    it('returns to the item the walk started from, not the re-ranked pick', async () => {
      flushInitialRequests(
        { good: [1], bad: [], click_times: {}, learned_scores: {} },
        [1, 2, 3].map((id) => ({ id, media_type: 'audio' })),
      );
      await settleResource();
      component.sortState.setSelectMode('top');
      component.sortState.setSortResults(
        [{ id: 1, score: 0.9 }, { id: 2, score: 0.8 }, { id: 3, score: 0.7 }],
        0.5,
      );
      // The vote on 1 advanced to 2 ...
      history().record(1);
      component.onMediaVoted({ id: 1, vote: 'good' });
      expect(component.mediaState.selectedId()).toBe(2);
      // ... and the re-sort it scheduled then landed without moving the selection.
      component.sortState.setSortResults(
        [{ id: 1, score: 0.9 }, { id: 3, score: 0.85 }, { id: 2, score: 0.6 }],
        0.5,
      );
      TestBed.tick();

      component.onNavigate('back');
      expect(component.mediaState.selectedId()).toBe(1);
      component.onNavigate('forward');
      expect(component.mediaState.selectedId()).toBe(2);

      // With no walk left to end, `↑` is the advance again.
      component.onNavigate('forward');
      expect(component.mediaState.selectedId()).toBe(3);
    });

    it('lands back on the "nothing left" pane when the walk started there', async () => {
      flushInitialRequests(allLabeled);
      await settleResource();
      history().record(1);
      history().record(2);
      // The last item voted on is still the selection behind the pane.
      component.mediaState.selectMedia(2);
      TestBed.tick();
      expect(component.centreExhausted()).toBe(true);

      component.onNavigate('back');
      TestBed.tick();
      expect(component.mediaState.selectedId()).toBe(2);
      expect(component.centreExhausted()).toBe(false);

      component.onNavigate('forward');
      TestBed.tick();
      expect(component.centreExhausted()).toBe(true);
    });

    it('returns to an item picked while the pane was up', async () => {
      flushInitialRequests(allLabeled);
      await settleResource();
      history().record(1);
      history().record(2);
      component.onMediaSelect(1);
      TestBed.tick();
      expect(component.centreExhausted()).toBe(false);

      component.onNavigate('back');
      expect(component.mediaState.selectedId()).toBe(2);

      component.onNavigate('forward');
      TestBed.tick();
      expect(component.mediaState.selectedId()).toBe(1);
      expect(component.centreExhausted()).toBe(false);
    });
  });

  describe('a label not in the dataset (#5769)', () => {
    const label = (over: Partial<DetectorLabelView> = {}): DetectorLabelView => ({
      id: 'e1',
      cid: null,
      filename: 'sunset.jpg',
      name: 'sunset.jpg',
      origin_name: 'sunset.jpg',
      label: 'good',
      md5: 'm',
      media_type: 'image',
      score: -1,
      time: 1,
      blurred: true,
      ...over,
    });

    /** Answer every labelset read in flight with *labels*. */
    function flushLabelset(...labels: DetectorLabelView[]): void {
      httpMock.match((r) => r.url.includes('/labels-detail')).forEach((req) =>
        req.flush({
          good: labels.filter((l) => l.label === 'good'),
          bad: labels.filter((l) => l.label === 'bad'),
          media_type: 'image',
        }),
      );
      TestBed.tick();
    }

    /** Detector `Det` holds *labels*, read as the Labels pile reads them. */
    async function holding(...labels: DetectorLabelView[]): Promise<void> {
      flushInitialRequests();
      await settleResource();
      component.trainableModelName.set('Det');
      TestBed.inject(LabelsetStateService).setModel('Det');
      TestBed.tick();
      flushLabelset(...labels);
    }

    it('shows the label in the centre, drawn as its pile tile is', async () => {
      await holding(label({ region_box: [0.1, 0.2, 0.5, 0.6] }));
      // The spec's media-type registry is empty; images draw thumbnails in the app.
      vi.spyOn(TestBed.inject(MediaTypeCapabilityService), 'usesThumbnails').mockReturnValue(true);
      component.onStrayLabelSelect(label());

      const stray = component.strayLabel();
      expect(stray).toMatchObject({ id: 'e1', name: 'sunset.jpg', label: 'good', isAudio: false, blurred: true });
      expect(stray!.thumbnailUrl).toContain('/api/detectors/Det/labels/e1/thumbnail');
      expect(stray!.thumbnailUrl).toContain('region=0.1000,0.2000,0.5000,0.6000');
      // A tick, not a settle: the thumbnail's blur state is a read left in flight.
      TestBed.tick();
      expect(fixture.nativeElement.querySelector('vt-center-panel vt-stray-label')?.textContent).toContain('sunset.jpg');
    });

    it('shows nothing of its own for a label whose item is in the dataset', async () => {
      await holding(label({ cid: 2 }));
      component.onStrayLabelSelect(label({ cid: 2 }));
      expect(component.strayLabel()).toBeNull();
    });

    it('sends its votes to the labelset: a flip shows at once, a removal takes it off screen', async () => {
      await holding(label());
      component.onStrayLabelSelect(label());

      component.onStrayLabelVoted({ id: 'e1', vote: 'bad' });
      const flip = httpMock.expectOne((r) => r.url.includes('/labels/e1/vote'));
      expect(flip.request.body).toEqual({ target: 'bad' });
      expect(component.strayLabel()?.label).toBe('bad');
      flip.flush({});
      TestBed.tick();
      flushLabelset(label({ label: 'bad' }));

      component.onStrayLabelVoted({ id: 'e1', vote: 'bad' });
      const removal = httpMock.expectOne((r) => r.url.includes('/labels/e1/vote'));
      expect(removal.request.body).toEqual({ target: 'remove' });
      expect(component.strayLabel()).toBeNull();
    });

    it('steps aside for a pick of an item, and ↑ returns to the item underneath', async () => {
      await holding(label());
      component.onMediaSelect(1);
      TestBed.tick();
      component.onStrayLabelSelect(label());
      TestBed.tick();
      expect(component.strayLabel()).not.toBeNull();

      component.onNavigate('forward');
      expect(component.strayLabel()).toBeNull();
      expect(component.mediaState.selectedId()).toBe(1);

      component.onStrayLabelSelect(label());
      component.onMediaSelect(2);
      expect(component.strayLabel()).toBeNull();
    });

    it('steps aside when something else moves the selection', async () => {
      await holding(label());
      component.onStrayLabelSelect(label());
      TestBed.tick();
      component.mediaState.selectMedia(2);
      TestBed.tick();
      expect(component.strayLabel()).toBeNull();
    });
  });

  it('should load votes on init', () => {
    flushInitialRequests();
    expect(component.voteState.goodVotes.size).toBe(0);
    expect(component.voteState.badVotes.size).toBe(0);
  });

  it('ends a live Find session before it reads the votes (#3212)', () => {
    // Find's bulk presumptions live in the same per-detector vote dicts the
    // Train window trains from, so reading /api/votes first would show the whole
    // collection as voted (and land Autopilot in a terminal phase on arrival).
    const loadVotes = vi.spyOn(TestBed.inject(VoteStateService), 'loadVotes');
    TestBed.tick();
    TestBed.tick();
    expect(loadVotes).not.toHaveBeenCalled();

    const handoff = httpMock.expectOne('/api/find/end-session');
    expect(handoff.request.method).toBe('POST');
    handoff.flush({ ok: true, ended: true });
    TestBed.tick();

    // Only now, against the votes the hand-off restored from the labelset.
    expect(loadVotes).toHaveBeenCalledTimes(1);
  });

  it('snaps both panels tight once medias first render', async () => {
    // Grid layout is unavailable in jsdom, so stub rAF to a no-op: we assert the
    // on-load snap is *kicked off* once content arrives (the divider used to be
    // the only trigger), not that the bounded readiness poll converges — it
    // can't without a real layout engine.
    vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(0);
    const snapSpy = vi.spyOn(
      component.panels as unknown as { snapWhenGridReady: (side: 'left' | 'right', attempt?: number) => void },
      'snapWhenGridReady',
    );
    flushInitialRequests();
    await settleResource();
    TestBed.tick();
    const started = snapSpy.mock.calls.filter(([, attempt]) => !attempt).map(([side]) => side);
    expect(started.sort()).toEqual(['left', 'right']);
  });

  describe('a left snap the Autopilot tab leaves owed (#4347)', () => {
    // Autopilot is on by default and its tab has no grid, so the on-load snap
    // has nothing to measure until the user opens Manual. jsdom lays nothing
    // out, so no poll ever lands here: these count the polls that start.
    let frames: FrameRequestCallback[];
    let raf: { mockRestore: () => void };
    let leftPolls: () => number;

    beforeEach(() => {
      frames = [];
      raf = vi.spyOn(window, 'requestAnimationFrame').mockImplementation((cb) => frames.push(cb));
      const snap = vi.spyOn(
        component.panels as unknown as { snapWhenGridReady: (side: 'left' | 'right', attempt?: number) => void },
        'snapWhenGridReady',
      );
      leftPolls = () => snap.mock.calls.filter(([side, attempt]) => side === 'left' && !attempt).length;
    });

    afterEach(() => raf.mockRestore());

    const runFrames = () => {
      while (frames.length) frames.shift()!(0);
    };

    async function openOnAutopilot(): Promise<LeftPanelComponent> {
      // The settings first, so the left is open when the medias land: a side
      // still folded then owes its snap without polling for it.
      TestBed.tick();
      TestBed.tick();
      httpMock
        .match((req) => req.url === '/api/settings' && req.method === 'GET')
        .forEach((req) => req.flush({ volume: 0.8, ...PANELS_OPEN }));
      await settleResource();
      flushInitialRequests();
      await settleResource();
      TestBed.tick();
      const left = fixture.debugElement.query(By.directive(LeftPanelComponent)).componentInstance as LeftPanelComponent;
      expect(left.activeTab()).toBe('autopilot');
      expect(leftPolls()).toBe(1);
      return left;
    }

    it('is retried when the Manual grid mounts', async () => {
      const left = await openOnAutopilot();
      runFrames(); // the on-load poll runs out with no grid on screen

      left.setTab('manual');
      await settleResource();
      expect(leftPolls()).toBe(2);
    });

    it('is not polled twice while the on-load poll is still running', async () => {
      const left = await openOnAutopilot();

      left.setTab('manual');
      await settleResource();
      expect(leftPolls()).toBe(1);
    });
  });

  describe('folding the side panels (#4673)', () => {
    /** Open the view on the saved settings *saved* (no hide keys: the hidden default).
     *  `settleResource`, not `settleZoneless`: the view's pollers keep requests
     *  open, so it never reads stable. */
    async function open(saved: Record<string, unknown> = {}): Promise<LeftPanelComponent> {
      TestBed.tick();
      TestBed.tick();
      httpMock
        .match((req) => req.url === '/api/settings' && req.method === 'GET')
        .forEach((req) => req.flush({ volume: 0.8, ...saved }));
      flushInitialRequests();
      await settleResource();
      return fixture.debugElement.query(By.directive(LeftPanelComponent)).componentInstance as LeftPanelComponent;
    }

    const el = () => fixture.nativeElement as HTMLElement;
    const layout = () => el().querySelector('.layout')!.classList;
    const settingsPuts = () =>
      httpMock.match((req) => req.url === '/api/settings' && req.method === 'PUT').map((req) => {
        req.flush({});
        return req.request.body;
      });

    it('opens Train with both sides folded by default', async () => {
      const left = await open();
      expect(left.activeTab()).toBe('autopilot');
      expect(layout()).toContain('layout--left-collapsed');
      expect(layout()).toContain('layout--right-collapsed');
      expect(el().querySelector('.panel-left .collapsed-steps')).not.toBeNull();
      expect(el().querySelector('vt-right-panel')).toBeNull();
      expect(el().querySelector('.panel-right .side-strip')!.textContent).toContain('Labels');
    });

    it('keeps the left open on the Manual tab, which is driven from its list', async () => {
      const left = await open();
      left.setTab('manual');
      await settleResource();
      expect(layout()).not.toContain('layout--left-collapsed');
      expect(el().querySelector('.left-tabs')).not.toBeNull();
    });

    it('opens the right from its strip and remembers it, keeping the left as it was', async () => {
      await open();
      el().querySelector<HTMLButtonElement>('.panel-right .side-strip')!.click();
      await settleResource();
      expect(el().querySelector('vt-right-panel')).not.toBeNull();
      expect(layout()).not.toContain('layout--right-collapsed');
      expect(layout()).toContain('layout--left-collapsed');
      expect(settingsPuts()).toEqual([{ hide_right_panel: false }]);
    });

    it('folds a side open in the settings from its own arrow, keeping its width for later', async () => {
      await open({ hide_left_panel: false, hide_right_panel: false });
      expect(layout()).not.toContain('layout--right-collapsed');
      component.panels.onWidthChange('right', 260);
      el().querySelector<HTMLButtonElement>('.panel-right .side-bar button')!.click();
      await settleResource();
      expect(layout()).toContain('layout--right-collapsed');
      expect(settingsPuts()).toEqual([{ hide_right_panel: true }]);
      expect(component.panels.rightWidth()).toBe(260);
      expect(component.panels.rightExtent()).toBe(component.panels.COLLAPSED_WIDTH);
    });

    it('opens a folded side only once its divider is dragged past the panel minimum', async () => {
      await open();
      const panels = component.panels;
      panels.onWidthChange('right', panels.RIGHT_MIN - 50);
      panels.onResizeEnd('right', panels.RIGHT_MIN - 50);
      expect(component.rightCollapsed()).toBe(true);
      expect(settingsPuts()).toEqual([]);

      panels.onWidthChange('right', panels.RIGHT_MIN + 30);
      expect(component.rightCollapsed()).toBe(false);
      expect(panels.rightWidth()).toBe(panels.RIGHT_MIN + 30);
      expect(settingsPuts()).toEqual([{ hide_right_panel: false }]);
    });

    it('polls the votes with the right folded: the poll is the view\'s', async () => {
      const poll = vi.spyOn(TestBed.inject(VoteStateService), 'startPolling');
      await open();
      expect(el().querySelector('vt-right-panel')).toBeNull();
      expect(poll).toHaveBeenCalled();
    });
  });

  it('should render 3-panel layout', () => {
    flushInitialRequests();
    TestBed.tick();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.panel-left')).toBeTruthy();
    expect(el.querySelector('.panel-center')).toBeTruthy();
    expect(el.querySelector('.panel-right')).toBeTruthy();
  });

  it('should handle text sort', () => {
    flushInitialRequests();
    component.onTextSort('cat');
    expect(component.sortState.sortBusy).toBe(true);

    const req = httpMock.expectOne('/api/sort');
    expect(req.request.body).toEqual({ text: 'cat' });
    req.flush({
      results: [{ id: 2, similarity: 0.9 }, { id: 1, similarity: 0.3 }],
      threshold: 0.5,
    });

    expect(component.sortState.sortBusy).toBe(false);
    expect(component.sortState.sortOrder).toEqual([{ id: 2, score: 0.9 }, { id: 1, score: 0.3 }]);
    expect(component.sortState.threshold).toBe(0.5);
  });

  it('should handle learned sort', () => {
    flushInitialRequests();
    // Set votes via vote state service
    component.voteState.loadVotes();
    httpMock.expectOne('/api/votes').flush({ good: [1], bad: [2], click_times: {}, learned_scores: {} });

    component.onLearnedSort();
    expect(component.sortState.sortBusy).toBe(true);

    const req = httpMock.expectOne('/api/learned-sort');
    req.flush({
      status: 'done',
      results: [{ id: 1, score: 0.8 }, { id: 2, score: 0.2 }],
      threshold: 0.5,
    });

    expect(component.sortState.sortBusy).toBe(false);
    expect(component.sortState.sortOrder!.length).toBe(2);
  });

  it('should not trigger learned sort without votes', () => {
    flushInitialRequests();
    component.onLearnedSort();
    // No HTTP request should be made
    expect(component.sortState.sortBusy).toBe(false);
  });

  it('should handle media selection', () => {
    flushInitialRequests();
    component.onMediaSelect(2);
    expect(component.mediaState.selectedId()).toBe(2);
  });

  it('should handle sort mode change', () => {
    flushInitialRequests();
    component.onSortModeChange('learned');
    expect(component.sortState.sortMode).toBe('learned');
  });

  it('should handle select mode change to new', () => {
    flushInitialRequests();
    // autoSelectNext (and thus the coverage-atlas fetch for 'new' mode) only
    // runs when there is a sort order to act on, so seed one first.
    component.sortState.setSortResults(
      [{ id: 2, score: 0.9 }, { id: 1, score: 0.3 }],
      0.5,
    );
    component.onSelectModeChange('new');
    expect(component.sortState.selectMode).toBe('new');

    // With a sort order present the diversity fetch POSTs the scores.
    const req = httpMock.expectOne('/api/coverage-atlas/next');
    req.flush({ id: 1, coverage_level: 2.0, exhausted: false });
    expect(component.mediaState.selectedId()).toBe(1);
  });

  /**
   * #4307: the centre panel keeps the voted item swiped off-screen while this
   * binding is true, so it has to reach the panel for exactly the round-trip.
   */
  it('tells the centre panel while the New-mode advance is in the air', () => {
    flushInitialRequests();
    component.sortState.setSortResults(
      [{ id: 2, score: 0.9 }, { id: 1, score: 0.3 }],
      0.5,
    );
    component.onSelectModeChange('new');
    TestBed.tick();
    const centre = fixture.debugElement.query(By.directive(CenterPanelComponent))
      .componentInstance as CenterPanelComponent;
    expect(centre.advancePending()).toBe(true);

    // The tick also lets the view's own nothing-selected effect ask for an item,
    // so a second probe is in the air: the wait ends when every one has answered.
    const probes = httpMock.match('/api/coverage-atlas/next');
    expect(probes.length).toBeGreaterThan(0);
    probes.forEach((probe) => probe.flush({ id: 1, coverage_level: 2.0 }));
    TestBed.tick();
    expect(centre.advancePending()).toBe(false);
    expect(component.mediaState.selectedId()).toBe(1);
  });

  it('should reselect media when switching select mode to top', () => {
    flushInitialRequests();

    // Set up sort order so autoSelectNext has something to work with
    component.sortState.setSortResults(
      [{ id: 2, score: 0.9 }, { id: 1, score: 0.3 }],
      0.5,
    );

    // Mark id 2 as voted so the top unlabeled is id 1... wait, need to set votes
    component.voteState.loadVotes();
    httpMock.expectOne('/api/votes').flush({ good: [2], bad: [], click_times: {}, learned_scores: {} });

    // Switch to top mode
    component.onSelectModeChange('top');
    expect(component.sortState.selectMode).toBe('top');
    // Should auto-select id 1 (first unlabeled in sort order)
    expect(component.mediaState.selectedId()).toBe(1);
  });

  it('should reselect media when switching select mode to hard', () => {
    flushInitialRequests();

    // Set up sort order with threshold
    component.sortState.setSortResults(
      [{ id: 2, score: 0.9 }, { id: 1, score: 0.4 }],
      0.5,
    );

    // Switch to hard mode
    component.onSelectModeChange('hard');
    expect(component.sortState.selectMode).toBe('hard');
    // id 1 (score 0.4) is closer to threshold 0.5 than id 2 (score 0.9)
    expect(component.mediaState.selectedId()).toBe(1);
  });

  it('should handle a balance change', () => {
    flushInitialRequests();
    component.onBetaChange(0.5);
    expect(component.sortState.beta).toBe(0.5);

    const req = httpMock.expectOne((r) => r.url === '/api/balance' && r.method === 'POST');
    expect(req.request.body).toEqual({ beta: 0.5 });
    req.flush({ ...wireBalance('unchecked', { beta: 0.5 }), threshold: null, n_returned: null });
  });

  /**
   * The spot check is Autopilot's Spot Check step (#4273, #4413): only
   * Autopilot starts one. The first time every light is green the phase
   * reaches `spot` and the view draws the check, and nothing on screen changes
   * for it (#5136): the item on screen stays, the next vote's advance shows the
   * check's pick in the centre panel, the votes are ordinary ones that retrain
   * nothing until the step ends, a whole round goes to the check, the finished
   * check's line is installed, and Autopilot reports Done with no click of its
   * own.
   */
  it('runs the check before Done through the centre panel, then reports Done', async () => {
    flushInitialRequests(undefined, [1, 2, 3, 4].map((id) => ({ id, media_type: 'audio' })));
    const autopilot = TestBed.inject(AutopilotStateService);
    const sortState = TestBed.inject(SortStateService);
    const resort = vi.spyOn(fixture.debugElement.injector.get(SortRunnerService), 'scheduleLearnedSort');
    const good = [1];
    const bad = [2];
    const flushVotes = () =>
      httpMock.match('/api/votes').forEach((req) =>
        req.flush({ good: [...good], bad: [...bad], click_times: {}, learned_scores: {} }),
      );
    // The server has reconciled each vote by the time the vote event fires.
    const cast = (id: number, vote: 'good' | 'bad') => {
      (vote === 'good' ? good : bad).push(id);
      component.voteState.loadVotes();
      flushVotes();
      component.onMediaVoted({ id, vote });
      flushVotes();
    };
    component.voteState.loadVotes();
    flushVotes();
    autopilot.activate();
    TestBed.tick();
    const ranked = {
      status: 'done',
      results: [{ id: 1, score: 0.8 }, { id: 3, score: 0.6 }, { id: 4, score: 0.45 }, { id: 2, score: 0.2 }],
      threshold: 0.5,
      balance: wireBalance('unchecked'),
    };
    autopilot.checkPhaseTransition(3, 0);
    TestBed.tick();
    httpMock.expectOne('/api/learned-sort').flush(ranked);
    autopilot.checkPhaseTransition(3, 4);
    TestBed.tick();
    httpMock.expectOne('/api/learned-sort').flush(ranked);
    await settleResource();
    const el = fixture.nativeElement as HTMLElement;
    // ↑ takes Boundary's pick: the user is on it.
    component.onNavigate('forward');
    expect(component.mediaState.selectedId()).toBe(3);

    // Every light green, after a reading that was not: the Spot Check step, and the view draws the check.
    autopilot.updateFromLabelingStatus({ smart: { status: 'green' }, stable: { status: 'yellow' }, span: { status: 'green' } } as unknown as LabelingStatusResponse);
    autopilot.updateFromLabelingStatus({ smart: { status: 'green' }, stable: { status: 'green' }, span: { status: 'green' } } as unknown as LabelingStatusResponse);
    autopilot.checkPhaseTransition(3, 4);
    await settleResource();
    // The check waits for the sort in flight to settle, so the balance it reads is this line's.
    httpMock.match('/api/learned-sort').forEach((req) => req.flush(ranked));
    await settleResource();
    expect(autopilot.state.phase).toBe('spot');
    expect(autopilot.state.spotCheck).toBe('done');
    httpMock.expectOne((req) => req.url === '/api/precision-check/start').flush({
      balance: wireBalance('unchecked'),
      check: {
        status: 'running',
        beta: 1,
        round: 1,
        rounds: 1,
        picks_per_round: 1,
        candidate: 32,
        start_candidate: 32,
        picks: [4],
        labelled: 0,
        right: 0,
        range: null,
        recall: null,
        fbeta: null,
      },
    });
    await settleResource();

    // Nothing on screen changes: the item there stays, in the centre panel.
    expect(component.mediaState.selectedId()).toBe(3);
    expect((el.querySelector('vt-center-panel') as HTMLElement).style.display).toBe('');
    expect(el.querySelector('.panel-center')!.textContent).not.toContain('Spot Check');

    // Its vote is an ordinary one, and the advance shows the check's pick.
    cast(3, 'bad');
    await settleResource();
    expect(component.mediaState.selectedId()).toBe(4);
    expect(httpMock.match((req) => req.url === '/api/precision-check/votes')).toEqual([]);

    // The pick's vote completes the round, which goes to the check whole.
    cast(4, 'good');
    await settleResource();
    expect(component.advancePending()).toBe(true);
    const votes = httpMock.expectOne((req) => req.url === '/api/precision-check/votes');
    expect(votes.request.body).toEqual({ votes: [{ id: 4, label: 'good' }] });
    const range = { lo: 0.55, hi: 1, labelled: 1, right: 1 };
    const recall = { lo: 0.3, hi: 0.7, labelled: 1, right: 1 };
    votes.flush({
      balance: wireBalance('checked', { precision: { ...range, stale: false }, recall: { ...recall, stale: false } }),
      check: {
        status: 'checked',
        beta: 1,
        round: 1,
        rounds: 1,
        picks_per_round: 1,
        candidate: 32,
        start_candidate: 32,
        picks: [],
        labelled: 1,
        right: 1,
        range,
        recall,
        fbeta: 0.7,
      },
    });
    flushVotes();
    await settleResource();

    // The check ended the step on its own: Autopilot reports Done, and the
    // finished check's line, re-cut server-side, is installed.
    expect(autopilot.state.phase).toBe('done');
    expect(autopilot.state.doneChecked).toBe(true);
    // The advance the round owed is Done's: Diversity's pick.
    expect(sortState.selectMode).toBe('new');
    httpMock
      .expectOne((req) => req.url === '/api/balance' && req.method === 'GET')
      .flush({ ...wireBalance('checked'), threshold: 0.3, n_returned: 2 });
    await settleResource();
    expect(sortState.threshold).toBe(0.3);
    expect(sortState.balance?.status).toBe('checked');
    // No vote in the step retrained the detector.
    expect(resort).not.toHaveBeenCalled();
  });

  it('skips the check before Done when the server says one just ran', async () => {
    flushInitialRequests();
    const autopilot = TestBed.inject(AutopilotStateService);
    component.voteState.loadVotes();
    httpMock.expectOne('/api/votes').flush({ good: [1], bad: [2], click_times: {}, learned_scores: {} });
    autopilot.activate();
    TestBed.tick();
    const ranked = { status: 'done', results: [{ id: 1, score: 0.8 }, { id: 2, score: 0.2 }], threshold: 0.5, balance: wireBalance('checked', { doneCheckDue: false }) };
    autopilot.checkPhaseTransition(3, 0);
    TestBed.tick();
    httpMock.expectOne('/api/learned-sort').flush(ranked);
    autopilot.checkPhaseTransition(3, 4);
    TestBed.tick();
    httpMock.expectOne('/api/learned-sort').flush(ranked);
    await settleResource();
    autopilot.updateFromLabelingStatus({ smart: { status: 'green' }, stable: { status: 'yellow' }, span: { status: 'green' } } as unknown as LabelingStatusResponse);
    autopilot.updateFromLabelingStatus({ smart: { status: 'green' }, stable: { status: 'green' }, span: { status: 'green' } } as unknown as LabelingStatusResponse);
    autopilot.checkPhaseTransition(3, 4);
    await settleResource();
    expect(autopilot.state.phase).toBe('done');
    expect(httpMock.match((req) => req.url === '/api/precision-check/start')).toEqual([]);
  });

  /**
   * #5774: Done used to be a step on the panel and a Toasty hint the next vote
   * cleared, and Autopilot served the next item all the while, so a user
   * clicking at speed voted on through it. Now the run stops there.
   */
  describe("Autopilot's stop at Done (#5774)", () => {
    const medias = Array.from({ length: 10 }, (_, i) => ({ id: i + 1, media_type: 'audio' }));
    const labeled = { good: [1, 2, 3], bad: [4, 5, 6, 7], click_times: {}, learned_scores: {} };
    const ranked = {
      status: 'done',
      results: medias.map((m, i) => ({ id: m.id, score: 1 - i / 10 })),
      threshold: 0.5,
      balance: wireBalance('checked', { doneCheckDue: false }),
    };
    const pane = () => fixture.nativeElement.querySelector('vt-center-panel .exhausted-pane') as HTMLElement | null;
    const button = (text: string) =>
      Array.from(pane()?.querySelectorAll('button') ?? []).find((b) => b.textContent!.includes(text)) as
        | HTMLButtonElement
        | undefined;

    /** A running Autopilot past its opening, with every light green: Done. */
    async function reachDone(): Promise<AutopilotStateService> {
      flushInitialRequests(labeled, medias);
      await settleResource();
      const autopilot = TestBed.inject(AutopilotStateService);
      autopilot.activate();
      autopilot.checkPhaseTransition(3, 4, 10);
      TestBed.tick();
      httpMock.match('/api/learned-sort').forEach((req) => req.flush(ranked));
      await settleResource();
      autopilot.updateFromLabelingStatus({ smart: { status: 'green' }, stable: { status: 'yellow' }, span: { status: 'green' } } as unknown as LabelingStatusResponse);
      autopilot.updateFromLabelingStatus({ smart: { status: 'green' }, stable: { status: 'green' }, span: { status: 'green' } } as unknown as LabelingStatusResponse);
      autopilot.checkPhaseTransition(3, 4, 10);
      await settleResource();
      httpMock.match('/api/learned-sort').forEach((req) => req.flush(ranked));
      await settleResource();
      expect(autopilot.state.phase).toBe('done');
      return autopilot;
    }

    it('says the detector is trained in place of a next item, and votes nothing', async () => {
      await reachDone();
      expect(component.autopilotDoneStop()).toBe(true);
      expect(component.centreExhausted()).toBe(true);
      expect(pane()!.querySelector('.exhausted-heading')!.textContent).toContain('Your detector is trained');
      expect(component.exhaustedDetail()).toContain('switch to Manual');
      // Nothing about undo: the stop is not a queue run dry.
      expect(component.exhaustedDetail()).not.toContain('undo');
      expect(button('Go to Dashboard')!.classList).toContain('btn--primary');
      expect(button('Keep labeling in Manual')).toBeTruthy();

      // The vote keys and buttons go inert, as on any "nothing left" pane.
      const center = fixture.debugElement.query(By.directive(CenterPanelComponent))
        .componentInstance as CenterPanelComponent;
      const voted = vi.spyOn(center.mediaVoted, 'emit');
      center.castVote('good');
      expect(voted).not.toHaveBeenCalled();
    });

    it('holds when a vote past Done moves a light off green: Done stays done (#4621)', async () => {
      const autopilot = await reachDone();
      autopilot.updateFromLabelingStatus({ smart: { status: 'green' }, stable: { status: 'yellow' }, span: { status: 'green' } } as unknown as LabelingStatusResponse);
      autopilot.checkPhaseTransition(4, 4, 10);
      await settleResource();
      httpMock.match('/api/learned-sort').forEach((req) => req.flush(ranked));
      await settleResource();
      expect(autopilot.state.phase).toBe('hard');
      expect(component.autopilotDoneStop()).toBe(true);
      expect(pane()).toBeTruthy();
    });

    it('starts no spot check past Done, though the line says one is due', async () => {
      const autopilot = await reachDone();
      // A light off green puts the phase underneath back on Boundary, where a
      // due check would otherwise start (#4496) and deal picks over the stop.
      autopilot.updateFromLabelingStatus({ smart: { status: 'green' }, stable: { status: 'yellow' }, span: { status: 'green' } } as unknown as LabelingStatusResponse);
      autopilot.checkPhaseTransition(4, 4, 10);
      TestBed.tick();
      expect(autopilot.state.phase).toBe('hard');
      const due = wireBalance('unchecked', { checkDue: true, separation: 0.7 });
      httpMock.match('/api/learned-sort').forEach((req) => req.flush({ ...ranked, balance: due }));
      await settleResource();
      expect(autopilot.state.spotCheck).toBeNull();
      expect(httpMock.match((req) => req.url === '/api/precision-check/start')).toEqual([]);
      expect(pane()).toBeTruthy();
    });

    it('lets the user pick an item to change its label, then comes back', async () => {
      await reachDone();
      component.onMediaSelect(1);
      TestBed.tick();
      expect(pane()).toBeNull();
      expect(component.voteHint()).toBeNull();

      component.onMediaVoted({ id: 1, vote: 'bad' });
      TestBed.tick();
      expect(pane()).toBeTruthy();
    });

    it('keeps labeling in Manual: Autopilot ends, and the next item shows', async () => {
      const autopilot = await reachDone();
      button('Keep labeling in Manual')!.click();
      await settleResource();

      const left = fixture.debugElement.query(By.directive(LeftPanelComponent)).componentInstance as LeftPanelComponent;
      expect(left.activeTab()).toBe('manual');
      expect(autopilot.running).toBe(false);
      expect(component.autopilotDoneStop()).toBe(false);
      expect(pane()).toBeNull();
      // The choice is remembered, as a click on the Manual tab's is.
      const put = httpMock.match((req) => req.url === '/api/settings' && req.method === 'PUT');
      expect(put.map((req) => req.request.body)).toContainEqual({ autopilot_enabled: false });
    });

    it('offers only the Dashboard under the Autopilot-only lock', async () => {
      const settingsState = TestBed.inject(SettingsStateService);
      await reachDone();
      settingsState.update({}).subscribe();
      httpMock
        .expectOne((req) => req.url === '/api/settings' && req.method === 'PUT')
        .flush({ volume: 0.8, ...PANELS_OPEN, autopilot_only: true });
      await settleResource();

      expect(component.manualOffered()).toBe(false);
      expect(button('Keep labeling in Manual')).toBeUndefined();
      expect(button('Go to Dashboard')).toBeTruthy();
      expect(component.exhaustedDetail()).not.toContain('Manual');
    });

    it('does not stop a run short of Done', async () => {
      flushInitialRequests(labeled, medias);
      await settleResource();
      const autopilot = TestBed.inject(AutopilotStateService);
      autopilot.activate();
      autopilot.checkPhaseTransition(3, 4, 10);
      TestBed.tick();
      httpMock.match('/api/learned-sort').forEach((req) => req.flush(ranked));
      await settleResource();
      expect(autopilot.state.phase).toBe('hard');
      expect(component.autopilotDoneStop()).toBe(false);
      expect(pane()).toBeNull();
    });
  });

  it('offers no check of its own on the Threshold control (only Autopilot runs one)', async () => {
    flushInitialRequests();
    await settleResource();
    const left = fixture.debugElement.query(By.directive(LeftPanelComponent)).componentInstance as LeftPanelComponent;
    left.setTab('manual');
    await settleResource();
    const sortState = TestBed.inject(SortStateService);
    sortState.setSortMode('learned');
    sortState.setSortResults([{ id: 1, score: 0.9 }, { id: 2, score: 0.4 }], 0.5, lineBalance('unchecked'));
    await settleResource();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('vt-balance .balance-state')).not.toBeNull();
    expect(el.querySelector('vt-balance .balance-state button')).toBeNull();
  });

  it('seeds the balance control from the detector on entry', () => {
    TestBed.tick();
    TestBed.tick();
    httpMock.match('/api/balance').forEach((req) => req.flush({ beta: 0.5 }));
    flushInitialRequests();
    expect(component.sortState.beta).toBe(0.5);
  });

  it('should render center panel component', () => {
    flushInitialRequests();
    TestBed.tick();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('vt-center-panel')).toBeTruthy();
  });

  it('should render right panel component', async () => {
    flushInitialRequests();
    // The right panel waits for the settings to say it is open.
    await settleResource();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('vt-right-panel')).toBeTruthy();
  });

  it('should resolve selectedMedia from selectedId', async () => {
    flushInitialRequests();
    await settleResource();
    component.onMediaSelect(2);
    expect(component.mediaState.selectedMedia).toBeTruthy();
    expect(component.mediaState.selectedMedia!.id).toBe(2);
  });

  it("walks Toasty's vote hint through Autopilot's phases (#4807)", async () => {
    const medias = Array.from({ length: 12 }, (_, i) => ({ id: i + 1, media_type: 'audio' }));
    flushInitialRequests(undefined, medias);
    await settleResource();
    component.onMediaSelect(2);
    TestBed.tick();
    // Autopilot runs (the left panel starts it) on a detector with no labels.
    expect(component.voteHint()).toBe('start-voting');

    const votes = (good: number[], bad: number[]) => {
      component.voteState.loadVotes();
      httpMock.match('/api/votes').forEach((req) => req.flush({ good, bad, click_times: {}, learned_scores: {} }));
      TestBed.tick();
      component.onMediaSelect(2);
      TestBed.tick();
    };
    // The run's first vote: Toasty moves beside Labels for one vote (#4824).
    votes([1], []);
    expect(component.voteHint()).toBeNull();
    expect(component.labelsHint()).toBe(true);
    const labelsHint = fixture.nativeElement.querySelector('.layout > vt-toasty-hint') as HTMLElement | null;
    expect(labelsHint?.textContent?.replace(/\s+/g, ' ')).toContain('Your vote went to Labels on the right');

    votes([1, 3], []);
    expect(component.labelsHint()).toBe(false);
    expect(component.voteHint()).toBe('find-goods');

    votes([1, 3, 4], []);
    expect(component.voteHint()).toBe('find-bads');

    votes([1, 3, 4], [5, 6, 7, 8]);
    expect(component.voteHint()).toBe('keep-voting');

    // The Spot Check step has its own hint (#5538). Its picks are just the
    // next items (#5136), so the hint stays over Good / Bad, as the others do.
    TestBed.inject(AutopilotStateService).beginSpotCheck('weak');
    TestBed.tick();
    httpMock.expectOne((req) => req.url === '/api/precision-check/start').flush({
      balance: wireBalance('unchecked'),
      check: {
        status: 'running', beta: 1, round: 1, rounds: 1, picks_per_round: 1, candidate: 32, start_candidate: 32,
        picks: [9, 10], labelled: 0, right: 0, range: null, recall: null, fbeta: null,
      },
    });
    TestBed.tick();
    expect(component.voteHint()).toBe('spot-check');
    component.onNavigate('forward');
    TestBed.tick();
    expect(component.mediaState.selectedId()).toBe(9);
    expect(component.voteHint()).toBe('spot-check');
    const spotHint = fixture.nativeElement.querySelector('vt-toasty-hint') as HTMLElement | null;
    expect(spotHint?.textContent?.replace(/\s+/g, ' ')).toContain("I'm double-checking your detector now.");
  });

  it("walks Toasty's hints from the user's first vote on a detector made from an example (#5229)", async () => {
    const medias = Array.from({ length: 12 }, (_, i) => ({ id: i + 1, media_type: 'audio' }));
    // The example is the detector's one Good, here and in its labelset (#3045):
    // still the run that trains it, and not a vote the user cast.
    flushInitialRequests({ good: [1], bad: [], click_times: {}, learned_scores: {} }, medias);
    await settleResource();
    component.onMediaSelect(2);
    TestBed.tick();
    expect(component.voteHint()).toBe('start-voting');
    expect(component.labelsHint()).toBe(false);

    const votes = (good: number[], bad: number[]) => {
      component.voteState.loadVotes();
      httpMock.match('/api/votes').forEach((req) => req.flush({ good, bad, click_times: {}, learned_scores: {} }));
      TestBed.tick();
      component.onMediaSelect(2);
      TestBed.tick();
    };
    votes([1, 3], []);
    expect(component.voteHint()).toBeNull();
    expect(component.labelsHint()).toBe(true);

    votes([1, 3, 4], []);
    expect(component.labelsHint()).toBe(false);
    expect(component.voteHint()).toBe('find-bads');
  });

  describe('changing a label (#4824)', () => {
    const medias = Array.from({ length: 12 }, (_, i) => ({ id: i + 1, media_type: 'audio' }));
    const labeled = { good: [1], bad: [5], click_times: {}, learned_scores: {} };

    it('says how to change a picked label, on a detector that already has labels', async () => {
      flushInitialRequests(labeled, medias);
      await settleResource();
      // An unlabeled pick on a run that did not train the detector: no hint.
      component.onMediaSelect(3);
      TestBed.tick();
      expect(component.voteHint()).toBeNull();

      // One picked from Labels.
      component.onMediaSelect(1);
      TestBed.tick();
      expect(component.voteHint()).toBe('revote');
      expect(component.labelsHint()).toBe(false);

      // A vote on it moves the label as the click lands, before its swipe
      // ends: the hint goes then, rather than naming the new label.
      component.voteState.applyOptimisticState(1, 'bad');
      TestBed.tick();
      expect(component.voteHint()).toBeNull();
    });

    it("ends when the user goes back to Autopilot's pick", async () => {
      flushInitialRequests(labeled, medias);
      await settleResource();
      component.sortState.setSelectMode('top');
      component.sortState.setSortResults([{ id: 5, score: 0.9 }, { id: 3, score: 0.4 }], 0.5);
      TestBed.tick();
      component.onMediaSelect(5);
      TestBed.tick();
      expect(component.voteHint()).toBe('revote');

      // Autopilot's current step (the left panel's refocus).
      component.onAutopilotRefocus();
      TestBed.tick();
      expect(component.mediaState.selectedId()).toBe(3);
      expect(component.voteHint()).toBeNull();
    });

    it("stands aside for the hand-off, and when there is no pick to go back to", async () => {
      flushInitialRequests(labeled, medias);
      await settleResource();
      component.onMediaSelect(1);
      TestBed.tick();
      expect(component.voteHint()).toBe('revote');

      TestBed.inject(AutopilotStateService).handoff.set({ kind: 'done', votes: 2 });
      TestBed.tick();
      expect(component.voteHint()).toBeNull();

      TestBed.inject(AutopilotStateService).handoff.set(null);
      component.autopilotExhausted.set(true);
      TestBed.tick();
      expect(component.voteHint()).toBeNull();
    });

    it('wins over fix-votes on the run that trains the detector', async () => {
      flushInitialRequests(undefined, medias);
      await settleResource();
      component.onMediaSelect(2);
      TestBed.tick();
      expect(component.voteHint()).toBe('start-voting');
      component.voteState.loadVotes();
      httpMock.match('/api/votes').forEach((req) => req.flush({ good: [1], bad: [], click_times: {}, learned_scores: {} }));
      TestBed.tick();
      expect(component.labelsHint()).toBe(true);

      // The user did what fix-votes says: opened Labels and clicked the vote.
      component.onMediaSelect(1);
      TestBed.tick();
      expect(component.labelsHint()).toBe(false);
      expect(component.voteHint()).toBe('revote');
    });
  });

  it('should return null selectedMedia when no selection', () => {
    flushInitialRequests();
    expect(component.mediaState.selectedMedia).toBeNull();
  });

  it('should auto-select next unlabeled media after text sort (top mode)', () => {
    flushInitialRequests();
    component.sortState.setSelectMode('top');
    // Mark id 2 as good via vote state
    component.voteState.loadVotes();
    httpMock.expectOne('/api/votes').flush({ good: [2], bad: [], click_times: {}, learned_scores: {} });

    component.onTextSort('test');
    const req = httpMock.expectOne('/api/sort');
    req.flush({
      results: [{ id: 2, similarity: 0.9 }, { id: 1, similarity: 0.3 }],
      threshold: 0.5,
    });

    // Should auto-select id 1 (first unlabeled)
    expect(component.mediaState.selectedId()).toBe(1);
  });

  it('should trigger text sort on autopilot start when session has text query', async () => {
    const session = TestBed.inject(LabelSessionService);
    session.textQuery = 'dog barking';
    flushInitialRequests();
    // The medias list rides an rxResource: its value commits on a microtask and
    // the media-type/autopilot effect runs on the next tick, so drain before the
    // deferred initial sort fires.
    await settleResource();

    // The left panel's ngOnInit already emits autopilotStart when autopilot is
    // enabled; with a text query and medias now loaded, that fires one initial
    // text sort. Drain it so the explicit onAutopilotStart() below is the
    // request under assertion.
    httpMock.match('/api/sort').forEach(req =>
      req.flush({
        results: [{ id: 1, similarity: 0.9 }, { id: 2, similarity: 0.3 }],
        threshold: 0.5,
      }),
    );

    // Simulate a second autopilot start (e.g. user re-entered autopilot).
    component.onAutopilotStart();

    const req = httpMock.expectOne('/api/sort');
    expect(req.request.body).toEqual({ text: 'dog barking' });
    req.flush({
      results: [{ id: 1, similarity: 0.9 }, { id: 2, similarity: 0.3 }],
      threshold: 0.5,
    });
    // Nobody has acted on the centre yet, so the view places it (#4318).
    TestBed.tick();

    expect(component.sortState.sortOrder).toBeTruthy();
    expect(component.mediaState.selectedId()).toBe(1);
  });

  it('should defer autopilot text sort until medias are loaded', async () => {
    const session = TestBed.inject(LabelSessionService);
    session.textQuery = 'cat meowing';

    // Call onAutopilotStart before medias are loaded
    component.onAutopilotStart();
    // No sort request yet (no medias)
    httpMock.expectNone('/api/sort');

    // Now trigger init which loads medias. The medias GET rides an rxResource
    // loader effect, so tick to issue it before flushing.
    TestBed.tick();
    TestBed.tick();
    httpMock.match('/api/medias/ids').forEach(req =>
      req.flush([{ id: 1, media_type: 'audio' }]),
    );
    httpMock.match('/api/find/end-session').forEach(req =>
      req.flush({ ok: true, ended: false }),
    );
    TestBed.tick();
    httpMock.match('/api/votes').forEach(req =>
      req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
    );
    httpMock.match('/api/settings').forEach(req =>
      req.flush({ volume: 0.8, ...PANELS_OPEN }),
    );
    httpMock.match('/api/dataset/status').forEach(req =>
      req.flush({ display_name: 'Test dataset' }),
    );
    httpMock.match('/api/balance').forEach(req =>
      req.flush({ beta: 1 }),
    );
    httpMock.match('/api/media-types').forEach(req =>
      req.flush({ media_types: [] }),
    );
    httpMock.match('/api/embedders').forEach(req =>
      req.flush([]),
    );

    // Drain the rxResource value commit + media-type/autopilot effect so the
    // deferred sort fires.
    await settleResource();

    // Now the deferred sort should fire
    const req = httpMock.expectOne('/api/sort');
    expect(req.request.body).toEqual({ text: 'cat meowing' });
    req.flush({
      results: [{ id: 1, similarity: 0.8 }],
      threshold: 0.5,
    });
    // Nobody has acted on the centre yet, so the view places it (#4318).
    TestBed.tick();

    expect(component.mediaState.selectedId()).toBe(1);
  });

  it('should not trigger text sort on autopilot start when no text query', () => {
    const session = TestBed.inject(LabelSessionService);
    session.textQuery = '';
    flushInitialRequests();

    component.onAutopilotStart();
    httpMock.expectNone('/api/sort');
  });

  describe('no-text dataset gating', () => {
    // Load a dataset whose media were embedded by a vision-only encoder
    // (DINOv3, supports_text=false) so the text-support checks resolve false.
    function loadNoTextDataset(): void {
      TestBed.tick();
      TestBed.tick();
      httpMock.match('/api/medias/ids').forEach(req =>
        req.flush([{ id: 1, media_type: 'image', embedder: 'dinov3' }]),
      );
      httpMock.match('/api/votes').forEach(req =>
        req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
      );
      httpMock.match('/api/settings').forEach(req => req.flush({ volume: 0.8, ...PANELS_OPEN }));
      httpMock.match('/api/dataset/status').forEach(req =>
        req.flush({ display_name: 'DINOv3 dataset' }),
      );
      httpMock.match('/api/balance').forEach(req => req.flush({ beta: 1 }));
      httpMock.match('/api/media-types').forEach(req => req.flush({ media_types: [] }));
      httpMock.match('/api/embedders').forEach(req =>
        req.flush({ embedders: [{ name: 'dinov3', supports_text: false }] }),
      );
    }

    it('reports text unsupported and disables autopilot for a text-hint-only detector', async () => {
      const session = TestBed.inject(LabelSessionService);
      session.textQuery = 'a red car';
      session.mediaExample = '';
      loadNoTextDataset();
      await settleResource();

      expect(component.textSupported).toBe(false);
      expect(component.autopilotDisabled).toBe(true);
    });

    it('skips the doomed autopilot text sort on a no-text dataset', async () => {
      const session = TestBed.inject(LabelSessionService);
      session.textQuery = 'a red car';
      session.mediaExample = '';
      loadNoTextDataset();
      await settleResource();

      // The deferred autopilot text sort must be dropped, never sent.
      httpMock.expectNone('/api/sort');
    });

    it('keeps autopilot available when the detector carries a media-example seed', async () => {
      const session = TestBed.inject(LabelSessionService);
      session.textQuery = '';
      session.mediaExample = 'example.jpg';
      // Keep the panel out of autopilot so we assert the gating getters
      // without firing an example sort that auto-start would kick off.
      component.autopilotEnabled.set(false);
      loadNoTextDataset();
      await settleResource();

      expect(component.textSupported).toBe(false);
      expect(component.autopilotDisabled).toBe(false);
    });
  });

  it('should trigger learned sort when autopilot transitions from bad to hard', () => {
    flushInitialRequests();

    const autopilot = TestBed.inject(AutopilotStateService);
    const sortState = TestBed.inject(SortStateService);

    // Set up votes so learned sort will fire
    component.voteState.loadVotes();
    httpMock.expectOne('/api/votes').flush({ good: [1], bad: [2], click_times: {}, learned_scores: {} });

    // Activate autopilot → good phase
    autopilot.activate();
    TestBed.tick();

    // Transition good → bad. The votes above gave the detector a labelset with
    // both classes, so the panel's first real reading of it turned retrain mode
    // on (#3535) — and in retrain mode every phase ranks with the model, so
    // this transition sorts too. Flush it so the one under assertion below is
    // the `hard` transition's.
    autopilot.checkPhaseTransition(3, 0);
    TestBed.tick();
    expect(autopilot.state.phase).toBe('bad');
    expect(autopilot.state.retrainMode).toBe(true);
    httpMock.expectOne('/api/learned-sort').flush({
      status: 'done',
      results: [{ id: 1, score: 0.8 }, { id: 2, score: 0.2 }],
      threshold: 0.5,
    });

    // Transition bad → hard: should trigger learned sort
    autopilot.checkPhaseTransition(3, 4);
    TestBed.tick();
    expect(autopilot.state.phase).toBe('hard');
    expect(sortState.selectMode).toBe('hard');
    expect(sortState.sortMode).toBe('learned');
    expect(sortState.sortBusy).toBe(true);

    // Flush the learned sort request
    const req = httpMock.expectOne('/api/learned-sort');
    req.flush({
      status: 'done',
      results: [{ id: 1, score: 0.8 }, { id: 2, score: 0.2 }],
      threshold: 0.5,
    });

    expect(sortState.sortBusy).toBe(false);
    expect(sortState.threshold).toBe(0.5);
  });

  it('runs the spot check itself when the labels separate weakly, but not on its opening (#4496)', async () => {
    flushInitialRequests();
    const autopilot = TestBed.inject(AutopilotStateService);
    component.voteState.loadVotes();
    httpMock.expectOne('/api/votes').flush({ good: [1], bad: [2], click_times: {}, learned_scores: {} });
    autopilot.activate();
    TestBed.tick();
    const due = wireBalance('unchecked', { checkDue: true, separation: 0.7 });
    const el = fixture.nativeElement as HTMLElement;

    // The opening (retrain mode ranks with the model here): a due check waits for the learned phases.
    autopilot.checkPhaseTransition(3, 0);
    TestBed.tick();
    expect(autopilot.state.phase).toBe('bad');
    httpMock.expectOne('/api/learned-sort').flush({ status: 'done', results: [{ id: 1, score: 0.8 }, { id: 2, score: 0.2 }], threshold: 0.5, balance: due });
    await settleResource();
    expect(httpMock.match((req) => req.url === '/api/precision-check/start')).toEqual([]);

    // Past it, the first learned sort that says a check is due runs the Spot Check step, with no word on screen.
    autopilot.checkPhaseTransition(3, 4);
    TestBed.tick();
    expect(autopilot.state.phase).toBe('hard');
    httpMock.expectOne('/api/learned-sort').flush({ status: 'done', results: [{ id: 1, score: 0.8 }, { id: 2, score: 0.2 }], threshold: 0.5, balance: due });
    await settleResource();
    expect(autopilot.state.phase).toBe('spot');
    expect(autopilot.state.spotCheck).toBe('weak');
    expect(el.querySelector('.panel-center')!.textContent).not.toContain('Spot Check');
    httpMock.expectOne((req) => req.url === '/api/precision-check/start');

    // Stopping Autopilot inside the step cancels the check, and the step underneath takes its Select back.
    component.onAutopilotStop();
    await settleResource();
    httpMock.expectOne((req) => req.url === '/api/precision-check/cancel');
    expect(TestBed.inject(SortStateService).selectMode).toBe('hard');
  });

  it('should switch to hard select mode when bouncing from new back to hard', () => {
    flushInitialRequests();

    const autopilot = TestBed.inject(AutopilotStateService);
    const sortState = TestBed.inject(SortStateService);

    // Set up votes so learned sort will fire
    component.voteState.loadVotes();
    httpMock.expectOne('/api/votes').flush({ good: [1], bad: [2], click_times: {}, learned_scores: {} });

    // Activate and advance to new phase
    autopilot.activate();
    TestBed.tick();
    autopilot.checkPhaseTransition(3, 0); // good → bad
    TestBed.tick();
    // Retrain mode is on (the labelset above has both classes), so the `bad`
    // phase ranks with the model as well — see #3535.
    httpMock.expectOne('/api/learned-sort').flush({
      status: 'done',
      results: [{ id: 1, score: 0.8 }, { id: 2, score: 0.2 }],
      threshold: 0.5,
    });
    autopilot.checkPhaseTransition(3, 4); // bad → hard
    TestBed.tick();
    // Flush learned sort from hard transition
    httpMock.expectOne('/api/learned-sort').flush({
      status: 'done',
      results: [{ id: 1, score: 0.8 }, { id: 2, score: 0.2 }],
      threshold: 0.5,
    });

    autopilot.updateFromLabelingStatus({
      good_count: 0,
      bad_count: 0,
      total_count: 0,
      smart: { status: 'green' },
      stable: { status: 'green' },
      span: { status: 'yellow' },
    });
    autopilot.checkPhaseTransition(10, 10); // hard → new
    TestBed.tick();
    expect(autopilot.state.phase).toBe('new');
    expect(sortState.selectMode).toBe('new');

    // Surprise vote causes smart to drop → bounce back to hard
    autopilot.updateFromLabelingStatus({
      good_count: 0,
      bad_count: 0,
      total_count: 0,
      smart: { status: 'yellow' },
      stable: { status: 'green' },
      span: { status: 'yellow' },
    });
    autopilot.checkPhaseTransition(12, 12); // new → hard
    TestBed.tick();
    expect(autopilot.state.phase).toBe('hard');
    expect(sortState.selectMode).toBe('hard');
    expect(sortState.sortMode).toBe('learned');
    expect(sortState.sortBusy).toBe(true);

    // Flush the learned sort request from bounce-back
    const req = httpMock.expectOne('/api/learned-sort');
    req.flush({
      status: 'done',
      results: [{ id: 1, score: 0.7 }, { id: 2, score: 0.3 }],
      threshold: 0.5,
    });
    expect(sortState.sortBusy).toBe(false);
  });

  it('should select hard items by index distance, not score distance', () => {
    flushInitialRequests();

    // Scores cluster above the threshold; by score distance, id 4 (0.55) is
    // closest to 0.5, but by index the threshold sits between id 4 and id 5.
    // Both sides of the boundary should get equal consideration.
    component.sortState.setSortResults(
      [
        { id: 1, score: 0.95 },
        { id: 2, score: 0.90 },
        { id: 3, score: 0.80 },
        { id: 4, score: 0.55 },  // index 3, just above threshold
        { id: 5, score: 0.10 },  // index 4, just below threshold
        { id: 6, score: 0.05 },  // index 5
      ],
      0.5,
    );

    // Vote on id 4 (the one right at the boundary). With score-based selection
    // the next pick would be id 3 (score 0.80, dist=0.30) over id 5 (score 0.10,
    // dist=0.40), biasing toward goods. Index-based should pick id 5 (index 4,
    // one step from threshold index 4) over id 3 (index 2, two steps away).
    component.voteState.loadVotes();
    httpMock.expectOne('/api/votes').flush({ good: [4], bad: [], click_times: {}, learned_scores: {} });

    component.onSelectModeChange('hard');
    expect(component.mediaState.selectedId()).toBe(5);
  });

  it('should advance past just-voted item even when vote state is stale', () => {
    flushInitialRequests();

    // Set up sort order in hard mode
    component.sortState.setSortResults(
      [{ id: 2, score: 0.9 }, { id: 1, score: 0.5 }],
      0.5,
    );
    component.sortState.setSelectMode('hard');

    // Simulate voting on id 1 (closest to threshold) but votes not yet loaded
    // (vote state still shows empty; the async loadVotes hasn't returned)
    component.onMediaVoted({ id: 1, vote: 'bad' });

    // Flush the loadVotes triggered by onMediaVoted
    httpMock.expectOne('/api/votes').flush({ good: [], bad: [], click_times: {}, learned_scores: {} });

    // Even with stale votes (id 1 not yet in badVotes), the selection should
    // have advanced to id 2 because onMediaVoted excludes the just-voted id.
    expect(component.mediaState.selectedId()).toBe(2);
  });

  it('should deactivate autopilot state when switching to manual mode', () => {
    flushInitialRequests();

    const autopilot = TestBed.inject(AutopilotStateService);
    autopilot.activate();
    expect(autopilot.running).toBe(true);
    expect(autopilot.state.phase).toBe('good');

    component.onAutopilotStop();
    expect(autopilot.running).toBe(false);
    expect(autopilot.state.phase).toBe('idle');
  });

  it('should not show resort prompt after switching to manual mode', () => {
    const session = TestBed.inject(LabelSessionService);
    session.textQuery = 'test query';
    flushInitialRequests();

    const autopilot = TestBed.inject(AutopilotStateService);
    autopilot.activate();
    component.onAutopilotStart();

    // Switch to manual mode
    component.onAutopilotStop();

    // Vote many times; resort prompt should never fire because autopilot is off
    for (let i = 0; i < 15; i++) {
      component.onMediaVoted({ id: 1, vote: 'good' });
      httpMock.match('/api/votes').forEach(req =>
        req.flush({ good: [1], bad: [], click_times: {}, learned_scores: {} }),
      );
    }

    expect(component.showResortPrompt()).toBe(false);
  });

  it('should not show resort prompt after phase transitions past good', () => {
    const session = TestBed.inject(LabelSessionService);
    session.textQuery = 'test query';
    flushInitialRequests();

    const autopilot = TestBed.inject(AutopilotStateService);
    autopilot.activate();
    component.onAutopilotStart();

    // Simulate optimistic votes that push good count past threshold
    component.voteState.loadVotes();
    httpMock.expectOne('/api/votes').flush({ good: [1, 2, 3], bad: [], click_times: {}, learned_scores: {} });

    // Phase should transition to 'bad' when checkResortPrompt eagerly checks
    // Vote 11 times (exceeding default resort interval of 10)
    for (let i = 0; i < 11; i++) {
      component.onMediaVoted({ id: 1, vote: 'bad' });
      httpMock.match('/api/votes').forEach(req =>
        req.flush({ good: [1, 2, 3], bad: [4], click_times: {}, learned_scores: {} }),
      );
    }

    // Phase should have transitioned to 'bad', so no resort prompt
    expect(autopilot.state.phase).toBe('bad');
    expect(component.showResortPrompt()).toBe(false);
  });

  it('tallies clicks and positives for the whole run of the current sort', () => {
    const session = TestBed.inject(LabelSessionService);
    session.textQuery = 'test query';
    const medias = Array.from({ length: 30 }, (_, i) => ({ id: i + 1, media_type: 'audio' }));
    flushInitialRequests(undefined, medias);

    const autopilot = TestBed.inject(AutopilotStateService);
    autopilot.activate();
    component.onAutopilotStart();

    // The server has already reconciled each vote by the time the vote event
    // fires, so answer the votes read with the post-vote state first.
    const good: number[] = [];
    const bad: number[] = [];
    const cast = (id: number, vote: 'good' | 'bad'): void => {
      (vote === 'good' ? good : bad).push(id);
      component.voteState.loadVotes();
      httpMock.match('/api/votes').forEach(req =>
        req.flush({ good: [...good], bad: [...bad], click_times: {}, learned_scores: {} }),
      );
      component.onMediaVoted({ id, vote });
      httpMock.match('/api/votes').forEach(req =>
        req.flush({ good: [...good], bad: [...bad], click_times: {}, learned_scores: {} }),
      );
    };

    cast(1, 'good');
    for (let id = 2; id <= 10; id++) cast(id, 'bad');

    expect(autopilot.state.phase).toBe('good');
    expect(component.showResortPrompt()).toBe(true);
    expect(component.resortSortClicks).toBe(10);
    expect(component.resortSortPositives).toBe(1);

    // Keeping the sort keeps the tally: the next prompt reports the whole run.
    component.onResortKeep();
    cast(11, 'good');
    expect(component.resortSortClicks).toBe(11);
    expect(component.resortSortPositives).toBe(2);

    // A different sort starts a fresh tally.
    component.onResortNewExample({ action: 'new-example', type: 'text', value: 'new query' });
    expect(component.resortSortClicks).toBe(0);
    expect(component.resortSortPositives).toBe(0);
  });

  it('opens the prompt once at the click cap, a run still in its opening (#4903)', () => {
    const session = TestBed.inject(LabelSessionService);
    session.textQuery = 'test query';
    const medias = Array.from({ length: STOP_CAP_VOTES + 20 }, (_, i) => ({ id: i + 1, media_type: 'audio' }));
    flushInitialRequests(undefined, medias);

    const autopilot = TestBed.inject(AutopilotStateService);
    autopilot.activate();
    component.onAutopilotStart();
    const bad: number[] = [];
    const cast = (id: number): void => {
      bad.push(id);
      component.voteState.loadVotes();
      httpMock.match('/api/votes').forEach(req => req.flush({ good: [], bad: [...bad], click_times: {}, learned_scores: {} }));
      component.onMediaVoted({ id, vote: 'bad' });
      httpMock.match('/api/votes').forEach(req => req.flush({ good: [], bad: [...bad], click_times: {}, learned_scores: {} }));
    };
    // Keep the sort whenever the prompt's own count brings it up, and push that
    // count out of reach, so only the cap can bring it up again.
    const keep = (): void => {
      component.onResortKeep();
      (component as unknown as { resortNextThreshold: number }).resortNextThreshold = 10_000;
    };
    for (let id = 1; id < STOP_CAP_VOTES; id++) {
      cast(id);
      if (component.showResortPrompt()) keep();
    }
    expect(autopilot.state.phase).toBe('good');
    expect(component.showResortPrompt()).toBe(false);
    cast(STOP_CAP_VOTES);
    expect(autopilot.state.atCap).toBe(true);
    expect(component.showResortPrompt()).toBe(true);
    keep();
    for (let id = STOP_CAP_VOTES + 1; id <= STOP_CAP_VOTES + 10; id++) cast(id);
    expect(component.showResortPrompt()).toBe(false);
  });

  describe('saving the re-sort to the detector (#4801)', () => {
    /** Train on `det1`, whose registry name is `my-det`. */
    function openOnDetector(): void {
      TestBed.inject(ActiveContextService).setActivePair('ds1', 'det1');
      TestBed.inject(LabelSessionService).textQuery = 'old query';
      flushInitialRequests();
      httpMock
        .match((req) => req.url === '/api/detectors/registry')
        .forEach((req) => req.flush({ detectors: [{ id: 'det1', name: 'my-det' }] }));
    }

    it('saves a new typed query as the detector example', () => {
      openOnDetector();

      component.onResortNewExample({ action: 'new-example', type: 'text', value: 'new query' });

      const put = httpMock.expectOne('/api/detectors/my-det/examples');
      expect(put.request.method).toBe('PUT');
      expect(put.request.body).toEqual({ examples: [{ type: 'text', value: 'new query' }] });
      put.flush({ success: true, name: 'my-det', examples: put.request.body.examples });
    });

    it('saves a new media example as an unlabeled seed, not a Good', () => {
      openOnDetector();

      component.onResortNewExample({ action: 'new-example', type: 'media', value: 'x.png' });

      const put = httpMock.expectOne('/api/detectors/my-det/examples');
      expect(put.request.body).toEqual({ examples: [{ type: 'media', value: 'x.png', labeled: false }] });
      put.flush({ success: true, name: 'my-det', examples: put.request.body.examples });
    });
  });

  describe('a received, read-only detector (#5578)', () => {
    const linked = {
      id: 'det1',
      name: 'Cats',
      sync_mode: 'linked',
      sharing: { remote_ref: 'c-1', source_name: 'team', remote_owner: 'ana' },
    };
    const fork = { id: 'det2', name: 'Cats (fork)', sync_mode: 'forked', sharing: null };

    /** Answer every registry read in flight with *detectors*. */
    function answerRegistry(detectors: unknown[]): void {
      httpMock.match('/api/datasets/registry').forEach((req) => req.flush({ datasets: [] }));
      httpMock.match('/api/detectors/registry').forEach((req) => req.flush({ detectors }));
    }

    it('disables voting up front, refuses a grid vote with a Fork, and opens voting again in the fork', async () => {
      TestBed.inject(ActiveContextService).setActivePair('ds1', 'det1');
      flushInitialRequests();
      TestBed.inject(DatasetStateService).refresh();
      answerRegistry([linked]);
      await settleResource();

      const center = fixture.debugElement.query(By.directive(CenterPanelComponent))
        .componentInstance as CenterPanelComponent;
      expect(center.readOnly()).toBe(true);
      // Autopilot only asks for votes: its tab is off, and says why.
      const autopilotTab = (Array.from(fixture.nativeElement.querySelectorAll('.left-tab')) as HTMLElement[]).find(
        (b) => b.textContent?.includes('Autopilot'),
      ) as HTMLButtonElement;
      expect(autopilotTab.disabled).toBe(true);
      expect(autopilotTab.title).toContain('Read-only: fork to edit');

      // A vote from a grid card or the Labels panel: refused before any request.
      const toast = TestBed.inject(ToastService);
      component.onHoverVote({ id: 1, vote: 'good' });
      expect(httpMock.match((req) => req.method === 'POST' && req.url.includes('vote'))).toEqual([]);
      expect(toast.toasts.at(-1)?.message).toContain('Read-only: fork to edit');
      expect(toast.toasts.at(-1)?.action?.label).toBe('Fork');

      // The fork lands, from wherever it was started: Train follows the copy
      // once the registry lists it.
      const switchTo = vi.spyOn(TestBed.inject(ContextSwitchService), 'switchTo').mockImplementation(() => undefined);
      const forked = TestBed.inject(DetectorSharingFlowsService).fork({ id: 'det1', name: 'Cats' });
      httpMock
        .expectOne('/api/detectors/registry/det1/fork')
        .flush({ ok: true, message: "Forked 'Cats' as 'Cats (fork)'.", detector: fork, remote_sync: null });
      await forked;
      expect(switchTo).not.toHaveBeenCalled();
      answerRegistry([linked, fork]);
      // `detectors$` is the registry signal through `toObservable`: an effect.
      await settleResource();
      expect(switchTo).toHaveBeenCalledWith('ds1', 'det2');

      // The switch promotes the copy; its voting is open.
      TestBed.inject(ActiveContextService).setActivePair('ds1', 'det2');
      await settleResource();
      expect(center.readOnly()).toBe(false);
      expect(autopilotTab.title).not.toContain('Read-only');
    });
  });

  it('does not count a click that toggled a positive off', () => {
    const session = TestBed.inject(LabelSessionService);
    session.textQuery = 'test query';
    flushInitialRequests();

    const autopilot = TestBed.inject(AutopilotStateService);
    autopilot.activate();
    component.onAutopilotStart();

    // Item 1 is no longer good once the vote lands: the click un-voted it.
    component.onMediaVoted({ id: 1, vote: 'good' });
    httpMock.match('/api/votes').forEach(req =>
      req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
    );

    expect(component.resortSortClicks).toBe(1);
    expect(component.resortSortPositives).toBe(0);
  });

  it('should re-select autopilot suggestion on refocus', () => {
    flushInitialRequests();

    // Set up sort order and select mode
    component.sortState.setSortResults(
      [{ id: 2, score: 0.9 }, { id: 1, score: 0.3 }],
      0.5,
    );
    component.sortState.setSelectMode('top');

    // Manually select a different media (simulating user clicking right panel)
    component.onMediaSelect(1);
    expect(component.mediaState.selectedId()).toBe(1);

    // Refocus should re-select the autopilot suggestion (top unlabeled = id 2)
    component.onAutopilotRefocus();
    expect(component.mediaState.selectedId()).toBe(2);
  });

  it('should clear stale autopilot state from previous session on init', () => {
    const autopilot = TestBed.inject(AutopilotStateService);
    // Simulate leftover state from a previous detector session
    autopilot.activate();
    autopilot.checkPhaseTransition(3, 0); // advance to 'bad'
    expect(autopilot.state.phase).toBe('bad');

    // Creating a new label-view should clear stale state
    const freshFixture = TestBed.createComponent(LabelViewComponent);
    TestBed.tick();

    // After init, autopilot should be in 'good' phase (cleared then re-activated
    // by the child autopilot panel), NOT stuck in 'bad' from the old session
    expect(autopilot.state.phase).toBe('good');

    freshFixture.componentInstance.ngOnDestroy();
    httpMock.match(() => true);
    freshFixture.destroy();
  });

  it("drops Toasty's hand-off when the Train view goes away (#5354)", () => {
    // The header shows the hand-off on Tune and Browse as well, so one left up
    // here would say "Your detector is trained!" over a Find run's map.
    const autopilot = TestBed.inject(AutopilotStateService);
    flushInitialRequests();
    autopilot.handoff.set({ kind: 'done', votes: 25 });

    fixture.destroy();

    expect(autopilot.handoff()).toBeNull();
  });

  it('should clear stale vote state so autopilot starts in good phase', () => {
    const autopilot = TestBed.inject(AutopilotStateService);
    const voteState = TestBed.inject(VoteStateService);

    // Simulate leftover votes from a previous session (e.g. old detector)
    voteState.applyOptimisticState(1, 'good');
    voteState.applyOptimisticState(2, 'good');
    voteState.applyOptimisticState(3, 'good');
    voteState.applyOptimisticState(4, 'bad');
    voteState.applyOptimisticState(5, 'bad');
    voteState.applyOptimisticState(6, 'bad');
    voteState.applyOptimisticState(7, 'bad');
    expect(voteState.goodVotes.size).toBe(3);
    expect(voteState.badVotes.size).toBe(4);

    // Creating a new label-view should clear stale votes before autopilot
    // activates, so it starts in 'good' phase (NOT 'hard'/Refine Boundary)
    const freshFixture = TestBed.createComponent(LabelViewComponent);
    TestBed.tick();

    expect(voteState.goodVotes.size).toBe(0);
    expect(voteState.badVotes.size).toBe(0);
    expect(autopilot.state.phase).toBe('good');

    freshFixture.componentInstance.ngOnDestroy();
    httpMock.match(() => true);
    freshFixture.destroy();
  });

  // Issue #2921: sort work started for one (dataset, detector) pair must not
  // apply its results into whatever pair is active when it finally settles.
  // Detector scoring and learned-sort training both run for minutes, so a
  // context switch mid-run used to leave the old subscription live, calling
  // `applySortWindow` — and then auto-selecting an id that need not exist in
  // the new dataset — against the new pair.
  describe('pair-switch supersession', () => {
    /** Seed an active pair *before* ngOnInit so the `pair$` replay is the
     *  subscription's skipped first emission rather than a spurious reload. */
    function seedPair(): ActiveContextService {
      const activeContext = TestBed.inject(ActiveContextService);
      activeContext.setActivePair('ds1', 'det1');
      return activeContext;
    }

    /** The detector-registry read the switch fires off `modelId$` needs its
     *  real shape; the catch-all `[]` drain elsewhere would break its handler. */
    function flushDetectorRegistry(): void {
      httpMock
        .match((req) => req.url.startsWith('/api/detectors'))
        .forEach((req) => req.flush({ detectors: [] }));
    }

    it('cancels an in-flight detector scoring run when the active pair changes', () => {
      const activeContext = seedPair();
      flushInitialRequests();
      flushDetectorRegistry();

      component.onModelSelected('det1');
      const staleScore = httpMock.expectOne('/api/find-label');
      expect(component.sortState.sortBusy).toBe(true);

      activeContext.setActivePair('ds2', 'det2');
      flushDetectorRegistry();

      // Aborted client-side, so the old pair's ranking can never be installed.
      expect(staleScore.cancelled).toBe(true);
      // That subscription carries no `finalize`, so `reloadForNewPair` resets
      // the busy flag itself — otherwise the overlay would hang forever.
      expect(component.sortState.sortBusy).toBe(false);
      expect(component.sortState.sortOrder ?? []).toEqual([]);
    });

    // #5155: a restart takes the backend's session state with it, so once the
    // lost pair is loaded again the view starts over on it as on a switch.
    it('cancels an in-flight scoring run and starts over when the lost pair is loaded again', () => {
      const activeContext = seedPair();
      flushInitialRequests();
      flushDetectorRegistry();

      component.onModelSelected('det1');
      const staleScore = httpMock.expectOne('/api/find-label');
      expect(component.sortState.sortBusy).toBe(true);

      pairReloaded.next();
      flushDetectorRegistry();

      expect(staleScore.cancelled).toBe(true);
      expect(component.sortState.sortBusy).toBe(false);
      // Same pair as before: nothing switched, the view reloaded in place.
      expect(activeContext.datasetId).toBe('ds1');
      TestBed.tick();
      expect(httpMock.match('/api/medias/ids').length).toBe(1);
    });

    it('clears the centre viewer selection, and repaints, when the pair changes', async () => {
      const activeContext = seedPair();
      flushInitialRequests();
      flushDetectorRegistry();
      // The stub list rides `rxResource`, so `selectedMedia` cannot resolve id
      // 1 into a media until the loader's value has landed.
      await settleResource();

      // The user is looking at an item from pair 1.
      component.mediaState.selectMedia(1);
      TestBed.tick();
      expect(fixture.nativeElement.querySelector('vt-center-panel .center-panel.empty')).toBeNull();

      activeContext.setActivePair('ds2', 'det2');
      flushDetectorRegistry();
      // Answer the reset's own media reload with a list that *also* carries id
      // 1. Ids restart at 1 in every dataset, so this collision is the common
      // case, not a contrived one — and it is what makes the assertion below
      // mean something: an uncleared selection resolves against the new list
      // and keeps the viewer populated, rather than merely surviving the
      // moment the resource is empty mid-reload.
      TestBed.tick();
      httpMock.match('/api/medias/ids').forEach((req) =>
        req.flush([
          { id: 1, media_type: 'audio' },
          { id: 2, media_type: 'audio' },
        ]),
      );
      await settleResource();
      expect(component.mediaState.mediasSignal().length).toBe(2);

      // Media ids are per-dataset, so the selection is pair-scoped state and
      // has to go with the ranking (#3489). Asserting through the DOM rather
      // than only on the signal is the point: the centre viewer stamps the
      // dataset id into its media URL and only rebuilds it when the media id
      // changes, so a clear that does not notify under zoneless change
      // detection would leave the stale pair-1 item painted
      // (`docs/FRONTEND.md` §5) — which is the bug, not the fix.
      expect(fixture.nativeElement.querySelector('vt-center-panel .center-panel.empty')).not.toBeNull();
      expect(component.mediaState.selectedId()).toBeNull();
    });

    it('stops polling a learned-sort job when the active pair changes', async () => {
      const activeContext = seedPair();
      flushInitialRequests();
      flushDetectorRegistry();

      component.voteState.loadVotes();
      httpMock
        .expectOne('/api/votes')
        .flush({ good: [1], bad: [2], click_times: {}, learned_scores: {} });

      component.onLearnedSort();
      httpMock.expectOne('/api/learned-sort').flush({ status: 'running', job_id: 'job-1' });

      // Positive control: the adaptivePoll job poll is genuinely running.
      await new Promise<void>((resolve) => setTimeout(resolve, 300));
      const firstPoll = httpMock.match((req) => req.url.startsWith('/api/learned-sort/result'));
      expect(firstPoll.length).toBe(1);
      firstPoll[0].flush({ status: 'running' });

      activeContext.setActivePair('ds2', 'det2');
      // Drain the reload's own requests so they can't be mistaken for a poll.
      // The two whose handlers read into the body need their real shape; a
      // bare `[]` from the catch-all would throw inside them.
      flushDetectorRegistry();
      httpMock.match('/api/labeling-status').forEach((req) =>
        req.flush({
          good_count: 0,
          bad_count: 0,
          total_count: 0,
          smart: { status: 'green' },
          stable: { status: 'green' },
          span: { status: 'green' },
        }),
      );
      httpMock.match(() => true).forEach((req) => {
        if (!req.cancelled) req.flush([]);
      });

      // The poll is torn down with the pair it belonged to: no further result
      // reads, so the finished job can never rank the new pair.
      await new Promise<void>((resolve) => setTimeout(resolve, 800));
      httpMock.expectNone((req) => req.url.startsWith('/api/learned-sort/result'));
      expect(component.sortState.sortBusy).toBe(false);
    });
  });

  // Issue #4092: opening Train from the dashboard on a new pair kept the last
  // session's sort controls *and* its ranking, and re-ran neither — so the
  // controls claimed a sort ("aaa") that was not the one on screen. The rule
  // now: the controls carry over, the ranking is dropped and re-derived.
  describe('fresh entry carries the sort over (#4092)', () => {
    async function enterWithVotes(): Promise<void> {
      flushInitialRequests();
      // Tick so the effect watching `votesLoaded` arms the entry seed *now*.
      // Left to the scheduled CD it arms a macrotask later, so the seed's
      // 300ms would start inside the 400ms below and the margin would be
      // whatever that CD pass took to arrive, which a loaded run can exceed.
      TestBed.tick();
      // The entry seed is deferred a beat, as the pair-switch one is.
      await new Promise<void>((resolve) => setTimeout(resolve, 400));
    }

    it('drops the previous session\'s ranking', async () => {
      component.autopilotEnabled.set(false);
      // A ranking left behind by the last Train/Find session, on other ids.
      component.sortState.setSortResults([{ id: 99, score: 0.9 }], 0.5);

      await enterWithVotes();

      expect(component.sortState.sortOrder).toEqual([]);
    });

    it('re-runs the carried text query against this pair with Autopilot off', async () => {
      component.autopilotEnabled.set(false);
      component.sortState.setTextQuery('aaa');

      await enterWithVotes();

      const textSort = httpMock.match('/api/sort');
      expect(textSort.length).toBe(1);
      expect(textSort[0].request.body).toEqual({ text: 'aaa' });
      textSort[0].flush({ results: [{ id: 2, similarity: 0.9 }, { id: 1, similarity: 0.1 }], threshold: 0.5 });
      TestBed.tick();
      // The first ranking seeds the centre, as it does after a pair switch.
      expect(component.mediaState.selectedId()).toBe(2);
    });

    it('leaves the sort to Autopilot when it is running', async () => {
      component.sortState.setTextQuery('aaa');
      TestBed.inject(LabelSessionService).textQuery = 'the hint';

      await enterWithVotes();

      // Only Autopilot's own seed sort, on the detector's hint — the backstop
      // does not add a second one on the carried query.
      const bodies = httpMock.match('/api/sort').map((r) => r.request.body);
      expect(bodies).not.toContainEqual({ text: 'aaa' });
    });
  });

  /**
   * #4318: a fresh entry fires more than one sort, and which one lands first
   * varies from visit to visit. Autopilot activates before the votes load, so
   * it guesses the detector is untrained and arms its text seed; the votes then
   * reveal a trained detector, and the retrain correction moves the phase onto
   * the learned sort. The centre used to be served from whichever ranking
   * landed first, and the text seed could land last and replace the learned
   * ranking outright. Every order below must end on the same item: the learned
   * ranking's Boundary pick.
   */
  describe('entry serves from the ranking it settles on (#4318)', () => {
    const medias = Array.from({ length: 10 }, (_, i) => ({ id: i + 1, media_type: 'audio' }));
    /** Three Goods and four Bads on this dataset, and a labelset holding both
     *  classes: Autopilot lands in retrain mode, at the Boundary phase. */
    const trainedVotes = {
      good: [1, 2, 3],
      bad: [4, 5, 6, 7],
      click_times: {},
      learned_scores: {},
      labelset_good_count: 3,
      labelset_bad_count: 4,
    };
    /** Top pick 9, Boundary pick 8. */
    const textRanking = {
      results: [9, 10, 8, 1, 2, 3, 4, 5, 6, 7].map((id, i) => ({ id, similarity: 0.9 - i * 0.1 })),
      threshold: 0.75,
    };
    /** Boundary pick 10: the item the entry must settle on. */
    const learnedRanking = {
      status: 'done',
      results: [1, 2, 3, 9, 10, 8, 4, 5, 6, 7].map((id, i) => ({
        id,
        score: [0.95, 0.9, 0.85, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05][i],
      })),
      threshold: 0.5,
      acq_threshold: 0.65,
    };

    beforeEach(() => {
      TestBed.inject(LabelSessionService).textQuery = 'the hint';
    });

    /** Answer the medias and the embedder registry: what the text seed waits on. */
    async function landMedias(): Promise<void> {
      httpMock.match('/api/medias/ids').forEach((req) => req.flush(medias));
      httpMock.match('/api/embedders').forEach((req) => req.flush([]));
      await settleResource();
      TestBed.tick();
    }

    /** Answer the Find hand-off and the votes it chains, then let the retrain
     *  correction and the phase change it causes run. */
    function landVotes(votes: Record<string, unknown> = trainedVotes): void {
      httpMock.match('/api/find/end-session').forEach((req) => req.flush({ ok: true, ended: false }));
      TestBed.tick();
      httpMock.match('/api/votes').forEach((req) => req.flush(votes));
      TestBed.tick();
    }

    /** Wait out the 300 ms deferral of the seed the votes armed. */
    async function waitOutSeed(): Promise<void> {
      TestBed.tick();
      await new Promise<void>((resolve) => setTimeout(resolve, 400));
    }

    function landLearnedSort(): void {
      httpMock.expectOne('/api/learned-sort').flush(learnedRanking);
      TestBed.tick();
    }

    it('drops a text seed still waiting on the medias once the votes show a trained detector', async () => {
      TestBed.tick();
      TestBed.tick();
      landVotes();
      expect(TestBed.inject(AutopilotStateService).state.phase).toBe('hard');
      await landMedias();

      httpMock.expectNone('/api/sort');
      landLearnedSort();
      expect(component.mediaState.selectedId()).toBe(10);
    });

    it('lets the learned sort supersede a text seed already in flight', async () => {
      TestBed.tick();
      TestBed.tick();
      await landMedias();
      const textSeed = httpMock.expectOne('/api/sort');
      landVotes();

      // Asked for after the seed, so the seed's answer is no longer wanted.
      expect(textSeed.cancelled).toBe(true);
      landLearnedSort();
      expect(component.sortState.sortOrder?.map((i) => i.id)).toEqual(learnedRanking.results.map((r) => r.id));
      expect(component.mediaState.selectedId()).toBe(10);
    });

    it('waits for the votes, then follows the ranking that lands after the first', async () => {
      TestBed.tick();
      TestBed.tick();
      await landMedias();
      httpMock.expectOne('/api/sort').flush(textRanking);
      TestBed.tick();
      // With the votes unread every item looks unlabeled, and the top of this
      // ranking is one the user labeled long ago: no pick yet.
      expect(component.mediaState.selectedId()).toBeNull();

      landVotes();
      // The Boundary phase's pick over the ranking on screen, for now.
      expect(component.mediaState.selectedId()).toBe(8);

      landLearnedSort();
      expect(component.mediaState.selectedId()).toBe(10);
    });

    it('leaves a clicked item where it is when a later ranking lands (#4092)', async () => {
      TestBed.tick();
      TestBed.tick();
      await landMedias();
      httpMock.expectOne('/api/sort').flush(textRanking);
      landVotes();
      expect(component.mediaState.selectedId()).toBe(8);

      component.onMediaSelect(9);
      landLearnedSort();
      expect(component.mediaState.selectedId()).toBe(9);
    });

    it('stops re-picking once the user votes', async () => {
      TestBed.tick();
      TestBed.tick();
      await landMedias();
      landVotes();
      landLearnedSort();
      expect(component.mediaState.selectedId()).toBe(10);

      component.onMediaVoted({ id: 10, vote: 'good' });
      const next = component.mediaState.selectedId();
      // The re-rank a vote schedules is the user's own labelling moving on,
      // not the entry: it must not re-place the centre.
      component.sortState.setSortWindow({
        items: [{ id: 9, score: 0.9 }, { id: 8, score: 0.1 }],
        threshold: 0.5,
        acqThreshold: 0.5,
        total: 2,
        hasMore: false,
        token: null,
        aboveThreshold: 1,
      });
      TestBed.tick();
      expect(component.mediaState.selectedId()).toBe(next);
    });

    it('trains once when the retrain seed fires during the phase change\'s learned sort (#4326)', async () => {
      TestBed.tick();
      TestBed.tick();
      await landMedias();
      httpMock.expectOne('/api/sort');
      landVotes();
      const learned = httpMock.expectOne('/api/learned-sort');

      // Still training when the retrain seed fires. A second request would be
      // parked by the server's job manager and trained all over again.
      await waitOutSeed();
      httpMock.expectNone('/api/learned-sort');

      learned.flush(learnedRanking);
      TestBed.tick();
      expect(component.mediaState.selectedId()).toBe(10);
    });

    /**
     * #4326: the same entry, on a detector whose labels come from another
     * dataset. The labelset holds both classes, so the votes still turn retrain
     * mode on, but this dataset has no votes and the phase stays at Good. No
     * phase change sorts, so the retrain seed is the only thing that moves the
     * run off the text hint. It used to stand down on the text seed when that
     * was still in flight, or when it had landed under a `learned` mode carried
     * over from the last session.
     */
    describe('when no phase change follows the retrain correction (#4326)', () => {
      /** Both classes in the labelset, no votes on this dataset. */
      const otherDatasetVotes = {
        good: [],
        bad: [],
        click_times: {},
        learned_scores: {},
        labelset_good_count: 3,
        labelset_bad_count: 4,
      };

      it('replaces a text seed still in flight', async () => {
        TestBed.tick();
        TestBed.tick();
        await landMedias();
        const textSeed = httpMock.expectOne('/api/sort');
        landVotes(otherDatasetVotes);
        const autopilot = TestBed.inject(AutopilotStateService);
        expect(autopilot.state.retrainMode).toBe(true);
        expect(autopilot.state.phase).toBe('good');
        httpMock.expectNone('/api/learned-sort');

        await waitOutSeed();
        const learned = httpMock.expectOne('/api/learned-sort');
        // Asked for after the seed, so the seed's answer can no longer land,
        // whichever of the two the server answers first.
        expect(textSeed.cancelled).toBe(true);
        learned.flush(learnedRanking);
        TestBed.tick();
        expect(component.sortState.sortMode).toBe('learned');
        expect(component.sortState.sortOrder?.map((i) => i.id)).toEqual(learnedRanking.results.map((r) => r.id));
        // The Good phase's pick: the top of the learned ranking.
        expect(component.mediaState.selectedId()).toBe(1);
      });

      it('replaces a landed text seed under a carried-over learned mode', async () => {
        // The last session ended on the learned sort, and the mode survives entry.
        component.sortState.setSortMode('learned');
        TestBed.tick();
        TestBed.tick();
        await landMedias();
        httpMock.expectOne('/api/sort').flush(textRanking);
        landVotes(otherDatasetVotes);
        // The Good phase's pick over the text ranking, for now.
        expect(component.mediaState.selectedId()).toBe(9);

        await waitOutSeed();
        httpMock.expectOne('/api/learned-sort').flush(learnedRanking);
        TestBed.tick();
        expect(component.sortState.sortOrder?.map((i) => i.id)).toEqual(learnedRanking.results.map((r) => r.id));
        expect(component.mediaState.selectedId()).toBe(1);
      });
    });
  });

  /**
   * #4736: an Autopilot run that opened on a typed query keeps that query's
   * set on screen while the server marks the learned sort `query_hold`, and
   * asks its Hard questions from the learned ranking behind it.
   */
  describe('the typed query\'s hold (#4736)', () => {
    const medias = Array.from({ length: 10 }, (_, i) => ({ id: i + 1, media_type: 'audio' }));
    const noVotes = { good: [], bad: [], click_times: {}, learned_scores: {}, labelset_good_count: 0, labelset_bad_count: 0 };
    /** The opening's three Goods and four Bads: Autopilot moves to Hard. */
    const openingVotes = {
      good: [1, 2, 3],
      bad: [4, 5, 6, 7],
      click_times: {},
      learned_scores: {},
      labelset_good_count: 3,
      labelset_bad_count: 4,
    };
    const TEXT_IDS = [9, 10, 8, 1, 2, 3, 4, 5, 6, 7];
    /** Hard pick 8; with 8 voted, 10. */
    const textRanking = {
      results: TEXT_IDS.map((id, i) => ({ id, similarity: 0.9 - i * 0.1 })),
      threshold: 0.75,
      sort_token: 'tok-text',
    };
    const LEARNED_IDS = [1, 2, 3, 4, 9, 5, 6, 7, 8, 10];
    /** With 8 voted, Hard pick 9: the cut falls at item 5, and 9 sits just above it. */
    const learnedRanking = {
      status: 'done',
      results: LEARNED_IDS.map((id, i) => ({ id, score: [0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2][i] })),
      threshold: 0.7,
      acq_threshold: 0.65,
      sort_token: 'tok-learned',
    };

    /** Enter Train on an unlabelled detector, its seed sort on screen, and label through the opening into Hard. */
    async function enterHard(seed: 'text' | 'example'): Promise<void> {
      TestBed.tick();
      TestBed.tick();
      httpMock.match('/api/medias/ids').forEach((req) => req.flush(medias));
      httpMock.match('/api/embedders').forEach((req) => req.flush([]));
      await settleResource();
      TestBed.tick();
      httpMock.expectOne(seed === 'text' ? '/api/sort' : '/api/example-sort-server').flush(textRanking);
      httpMock.match('/api/find/end-session').forEach((req) => req.flush({ ok: true, ended: false }));
      TestBed.tick();
      httpMock.match('/api/votes').forEach((req) => req.flush(noVotes));
      TestBed.tick();
      expect(TestBed.inject(AutopilotStateService).state.retrainMode).toBe(false);

      component.voteState.loadVotes();
      httpMock.match('/api/votes').forEach((req) => req.flush(openingVotes));
      TestBed.tick();
      expect(TestBed.inject(AutopilotStateService).state.phase).toBe('hard');
      TestBed.tick();
    }

    function landLearnedSort(queryHold: boolean): void {
      httpMock.expectOne('/api/learned-sort').flush({ ...learnedRanking, query_hold: queryHold });
      TestBed.tick();
    }

    it('keeps the typed query\'s set on screen and takes the Hard pick from the learned ranking', async () => {
      TestBed.inject(LabelSessionService).textQuery = 'the hint';
      await enterHard('text');
      expect(component.mediaState.selectedId()).toBe(8);

      landLearnedSort(true);
      expect(component.sortState.sortOrder?.map((i) => i.id)).toEqual(TEXT_IDS);
      expect(component.sortState.threshold).toBe(0.75);
      expect(component.sortState.sortMode).toBe('text');

      // The text sort's next pick would be 10.
      component.onMediaVoted({ id: 8, vote: 'bad' });
      expect(component.mediaState.selectedId()).toBe(9);

      // The vote re-sorts the learned ranking behind the text sort; the first
      // one the query no longer holds takes the screen.
      await new Promise<void>((resolve) => setTimeout(resolve, 400));
      landLearnedSort(false);
      expect(component.sortState.sortOrder?.map((i) => i.id)).toEqual(LEARNED_IDS);
      expect(component.sortState.threshold).toBe(0.7);
      expect(component.sortState.sortMode).toBe('learned');
    });

    it('puts the held learned ranking on screen when Autopilot stops', async () => {
      TestBed.inject(LabelSessionService).textQuery = 'the hint';
      await enterHard('text');
      landLearnedSort(true);
      expect(component.sortState.sortOrder?.map((i) => i.id)).toEqual(TEXT_IDS);

      component.onAutopilotStop();

      expect(component.sortState.sortOrder?.map((i) => i.id)).toEqual(LEARNED_IDS);
      expect(component.sortState.sortMode).toBe('learned');
      expect(component.sortState.selectMode).toBe('hard');
    });

    it('shows the learned ranking as before in a run that opened on an example', async () => {
      const session = TestBed.inject(LabelSessionService);
      session.textQuery = '';
      session.mediaExample = 'example.wav';
      await enterHard('example');

      landLearnedSort(true);

      expect(component.sortState.sortOrder?.map((i) => i.id)).toEqual(LEARNED_IDS);
      expect(component.sortState.sortMode).toBe('learned');
    });
  });

  // Issue #3510: a pair switch reloads medias and votes but re-ran no sort, so
  // the pair it landed on kept the empty ranking the reset left behind — an
  // empty work queue and a placeholder in the centre, where a fresh entry to
  // that same pair produces a ranking and an item. `reseedForNewPair` is the
  // backstop that ranks it.
  describe('pair-switch re-ranking', () => {
    /** Seed an active pair *before* ngOnInit so the `pair$` replay is the
     *  subscription's skipped first emission rather than a spurious reload. */
    function seedPair(): ActiveContextService {
      const activeContext = TestBed.inject(ActiveContextService);
      activeContext.setActivePair('ds1', 'det1');
      return activeContext;
    }

    /** The detector-registry read the switch fires off `modelId$` needs its
     *  real shape; the catch-all `[]` drain elsewhere would break its handler. */
    function flushDetectorRegistry(): void {
      httpMock
        .match((req) => req.url.startsWith('/api/detectors'))
        .forEach((req) => req.flush({ detectors: [] }));
    }

    /** Answer the reload the pair switch fires: medias, the find hand-off, and
     *  the votes read whose landing is what arms the reseed.
     *  @param labelset good/bad label counts the new pair's votes report. */
    async function flushPairReload(
      labelset: { good: number[]; bad: number[]; labelset?: [number, number] },
    ): Promise<void> {
      flushDetectorRegistry();
      TestBed.tick();
      await settleResource();
      httpMock.match('/api/medias/ids').forEach((req) =>
        req.flush([
          { id: 1, media_type: 'audio' },
          { id: 2, media_type: 'audio' },
        ]),
      );
      httpMock.match('/api/find/end-session').forEach((req) => req.flush({ ok: true, ended: false }));
      TestBed.tick();
      httpMock.match('/api/votes').forEach((req) =>
        req.flush({
          good: labelset.good,
          bad: labelset.bad,
          click_times: {},
          learned_scores: {},
          labelset_good_count: labelset.labelset?.[0] ?? labelset.good.length,
          labelset_bad_count: labelset.labelset?.[1] ?? labelset.bad.length,
        }),
      );
      TestBed.tick();
      // The reseed is deferred a beat so a re-rank riding the same vote load
      // gets there first; wait it out.
      await new Promise<void>((resolve) => setTimeout(resolve, 400));
    }

    it('re-runs the learned sort for a pair whose labelset has both classes', async () => {
      const activeContext = seedPair();
      flushInitialRequests();
      flushDetectorRegistry();
      component.sortState.setSortMode('learned');

      activeContext.setActivePair('ds2', 'det2');
      // The reset drops the old pair's ranking; nothing re-ranked it before.
      expect(component.sortState.sortOrder ?? []).toEqual([]);

      // Labelset counts without dataset votes: the detector carries labels from
      // another dataset, so learned sort is available and both medias here are
      // still unvoted (and so still selectable).
      await flushPairReload({ good: [], bad: [], labelset: [1, 1] });

      const rerank = httpMock.match('/api/learned-sort');
      expect(rerank.length).toBe(1);
      rerank[0].flush({
        status: 'done',
        results: [{ id: 2, score: 0.9 }, { id: 1, score: 0.1 }],
        threshold: 0.5,
      });
      TestBed.tick();
      expect(component.sortState.sortOrder?.length).toBe(2);
      // The ranking the switch produced seeds the centre the reset emptied.
      expect(component.mediaState.selectedId()).toBe(2);
    });

    it('re-runs Autopilot\'s text seed sort when the new pair has no labelset', async () => {
      const activeContext = seedPair();
      flushInitialRequests();
      flushDetectorRegistry();
      TestBed.inject(LabelSessionService).textQuery = 'a query';
      TestBed.inject(AutopilotStateService).activate(false);

      activeContext.setActivePair('ds2', 'det2');
      await flushPairReload({ good: [], bad: [] });

      // No labelset for the new pair, so learned sort is impossible: the switch
      // falls back to the same text sort Autopilot's activation fires on entry.
      httpMock.expectNone('/api/learned-sort');
      const textSort = httpMock.match('/api/sort');
      expect(textSort.length).toBe(1);
      expect(textSort[0].request.body).toEqual({ text: 'a query' });
    });

    it('rehydrates the learned sort with Autopilot off, when that is the mode', async () => {
      const activeContext = seedPair();
      component.autopilotEnabled.set(false);
      flushInitialRequests();
      flushDetectorRegistry();
      TestBed.inject(AutopilotStateService).clear();
      component.sortState.setSortMode('learned');

      activeContext.setActivePair('ds2', 'det2');
      await flushPairReload({ good: [], bad: [], labelset: [1, 1] });

      // The Phase-3 rehydration predates the backstop and does not depend on
      // Autopilot: a manual user who left the pair in learned mode lands on
      // learned-sorted content in the new one, with no mode toggle.
      expect(httpMock.match('/api/learned-sort').length).toBe(1);
    });

    it('seeds nothing with Autopilot off and no learned sort to rehydrate', async () => {
      const activeContext = seedPair();
      component.autopilotEnabled.set(false);
      flushInitialRequests();
      flushDetectorRegistry();
      TestBed.inject(AutopilotStateService).clear();
      TestBed.inject(LabelSessionService).textQuery = 'a query';

      activeContext.setActivePair('ds2', 'det2');
      await flushPairReload({ good: [], bad: [] });

      // The carried-over sort is Text with an empty query, so there is nothing
      // to re-run — and the detector's own hint must not hijack the sort mode
      // they chose (#4092: the sort carries over; Autopilot owns the hint).
      httpMock.expectNone('/api/sort');
      httpMock.expectNone('/api/learned-sort');
    });

    it('re-runs the carried text sort on the new pair with Autopilot off (#4092)', async () => {
      const activeContext = seedPair();
      component.autopilotEnabled.set(false);
      flushInitialRequests();
      flushDetectorRegistry();
      TestBed.inject(AutopilotStateService).clear();
      // Arm the entry seed now so the wait below reliably outlasts it.
      TestBed.tick();
      await new Promise<void>((resolve) => setTimeout(resolve, 400));
      httpMock.match('/api/sort');
      // The user's own sort: Text, "aaa". The new detector's hint is different,
      // and is Autopilot's to use, not the manual controls'.
      component.sortState.setTextQuery('aaa');
      TestBed.inject(LabelSessionService).textQuery = 'the new hint';

      activeContext.setActivePair('ds2', 'det2');
      await flushPairReload({ good: [], bad: [] });

      const textSort = httpMock.match('/api/sort');
      expect(textSort.length).toBe(1);
      expect(textSort[0].request.body).toEqual({ text: 'aaa' });
      expect(component.sortState.sortMode).toBe('text');
    });

    it('falls a carried learned sort back to Text when the new pair has no labelset (#4092)', async () => {
      const activeContext = seedPair();
      component.autopilotEnabled.set(false);
      flushInitialRequests();
      flushDetectorRegistry();
      TestBed.inject(AutopilotStateService).clear();
      // Arm the entry seed now so the wait below reliably outlasts it.
      TestBed.tick();
      await new Promise<void>((resolve) => setTimeout(resolve, 400));
      component.sortState.setSortMode('learned');
      component.sortState.setTextQuery('aaa');

      activeContext.setActivePair('ds2', 'det2');
      await flushPairReload({ good: [], bad: [] });

      // The Learned radio is disabled on this pair, so it must not stay checked.
      httpMock.expectNone('/api/learned-sort');
      expect(component.sortState.sortMode).toBe('text');
      expect(httpMock.match('/api/sort').map((r) => r.request.body)).toEqual([{ text: 'aaa' }]);
    });

    it('stands down when something already ranked the new pair', async () => {
      const activeContext = seedPair();
      flushInitialRequests();
      flushDetectorRegistry();
      component.sortState.setSortMode('learned');
      TestBed.inject(LabelSessionService).textQuery = 'a query';

      activeContext.setActivePair('ds2', 'det2');
      flushDetectorRegistry();
      TestBed.tick();
      await settleResource();
      httpMock.match('/api/medias/ids').forEach((req) =>
        req.flush([{ id: 1, media_type: 'audio' }, { id: 2, media_type: 'audio' }]),
      );
      httpMock.match('/api/find/end-session').forEach((req) => req.flush({ ok: true, ended: false }));
      TestBed.tick();
      httpMock.match('/api/votes').forEach((req) =>
        req.flush({
          good: [1],
          bad: [2],
          click_times: {},
          learned_scores: {},
          labelset_good_count: 1,
          labelset_bad_count: 1,
        }),
      );
      // A re-rank riding the same vote load (an Autopilot phase change) lands
      // its ranking first. The backstop must not train the same model again.
      // It runs through the view, as the phase change's does: the backstop
      // goes by the kind of sort that ranked the pair, not by `sortMode` (#4326).
      component.onLearnedSort(false);
      httpMock.expectOne('/api/learned-sort').flush({
        status: 'done',
        results: [{ id: 1, score: 0.9 }],
        threshold: 0.5,
      });
      TestBed.tick();
      await new Promise<void>((resolve) => setTimeout(resolve, 400));

      httpMock.expectNone('/api/learned-sort');
      httpMock.expectNone('/api/sort');
    });

    it('keeps Autopilot available while the new pair\'s votes are still loading', async () => {
      seedPair();
      flushInitialRequests();
      // A dataset whose embedder cannot embed text: Autopilot then has only the
      // labelset to seed from — and mid-switch that labelset is not loaded, so
      // its zeroed counts must not be read as "this detector has no labels".
      // They were, which stopped Autopilot for good on every switch onto a
      // no-text dataset, leaving the new pair unranked with no way back short
      // of re-entering the window (#3510).
      TestBed.inject(EmbedderCapabilityService).infos.set([
        { name: 'dinov2_patch', supports_text: false } as EmbedderInfo,
      ]);
      component.mediaState.loadMedias();
      TestBed.tick();
      await settleResource();
      httpMock.match('/api/medias/ids').forEach((req) =>
        req.flush([{ id: 1, media_type: 'image', embedders: ['dinov2_patch'] }]),
      );
      TestBed.tick();
      await settleResource();
      expect(component.textSupported).toBe(false);

      component.voteState.clear();
      expect(component.voteState.votesLoaded).toBe(false);
      expect(component.autopilotDisabled).toBe(false);

      // Once the votes land, an empty labelset really does mean Autopilot has
      // nothing to seed from.
      component.voteState.loadVotes();
      TestBed.tick();
      httpMock.match('/api/votes').forEach((req) =>
        req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
      );
      TestBed.tick();
      expect(component.voteState.votesLoaded).toBe(true);
      expect(component.autopilotDisabled).toBe(true);
    });

    // Issue #3535: Autopilot's retrain mode is guessed when the panel mounts,
    // which on entry is two round trips before `/api/votes` answers — so a
    // detector that arrives already trained activated as untrained. On a
    // dataset it has no votes for the phase never moves either, so nothing
    // corrected it later and the run stayed on the text hint.
    it('ranks with the model when the labelset lands after Autopilot activated', async () => {
      seedPair();
      // A detector carrying labels from another dataset: both classes in the
      // labelset, no votes on the dataset in front of us.
      flushInitialRequests({
        good: [],
        bad: [],
        click_times: {},
        learned_scores: {},
        labelset_good_count: 3,
        labelset_bad_count: 2,
      });
      flushDetectorRegistry();
      TestBed.tick();
      await settleResource();

      const autopilot = TestBed.inject(AutopilotStateService);
      expect(autopilot.running).toBe(true);
      // The run's first real reading of the labelset corrects the guess.
      expect(autopilot.state.retrainMode).toBe(true);
      // ...and the phase has nowhere to go, so no transition sorts for us.
      expect(autopilot.state.phase).toBe('good');

      await new Promise<void>((resolve) => setTimeout(resolve, 400));
      const learned = httpMock.match('/api/learned-sort');
      expect(learned.length).toBe(1);
      expect(component.sortState.sortMode).toBe('learned');
    });
  });

  // Issue #2948: the learned-sort result poll used `timer(200, 500)` +
  // `switchMap`, so every 500ms tick aborted the in-flight GET. A backend
  // slower than the interval — exactly the case while an MLP training job is
  // hogging the process — had every read cancelled, never saw a non-running
  // status, and left the panel on 'Training…' with `sortBusy` stuck true. One
  // transient HTTP error was also fatal, reporting 'Training failed' for a job
  // still running server-side.
  describe('learned-sort job polling', () => {
    /** Kick a learned-sort run off and leave it `running`, with the result poll
     *  live and its first read in flight. */
    function startRunningJob(): void {
      flushInitialRequests();
      component.voteState.loadVotes();
      httpMock
        .expectOne('/api/votes')
        .flush({ good: [1], bad: [2], click_times: {}, learned_scores: {} });

      component.onLearnedSort();
      httpMock.expectOne('/api/learned-sort').flush({ status: 'running', job_id: 'job-1' });
    }

    /** Result-poll reads issued since the last call (matching consumes them,
     *  so an empty result means "no *new* read was issued"). */
    function resultPolls(): TestRequest[] {
      return httpMock.match((req) => req.url.startsWith('/api/learned-sort/result'));
    }

    it('never cancels a result read that outlives the poll interval', async () => {
      startRunningJob();
      const first = resultPolls();
      expect(first.length).toBe(1);

      // Well past the 500ms fast cadence. The read is still alive (nothing
      // aborted it) and no second read piled up behind it: adaptivePoll waits
      // for each poll to finish before scheduling the next.
      await new Promise<void>((resolve) => setTimeout(resolve, 1500));
      expect(first[0].cancelled).toBe(false);
      expect(resultPolls().length).toBe(0);

      // The slow answer lands and ranks normally — under the old poll it never
      // could, because it was cancelled a second into its life.
      first[0].flush({
        status: 'done',
        results: [{ id: 1, score: 0.8 }, { id: 2, score: 0.2 }],
        threshold: 0.5,
      });
      expect(component.sortState.sortBusy).toBe(false);
      expect(component.sortState.sortStatus).toBe('');
      expect(component.sortState.sortOrder!.length).toBe(2);
    });

    it('rides out a transient poll failure instead of failing the run', async () => {
      startRunningJob();
      const first = resultPolls();
      expect(first.length).toBe(1);

      // A network-level failure: the job is untouched server-side, so the run
      // must stay busy rather than report failure.
      first[0].error(new ProgressEvent('error'));
      expect(component.sortState.sortBusy).toBe(true);
      expect(component.sortState.sortStatus).toBe('Training…');

      // The poll keeps ticking and the run completes on the next read.
      await new Promise<void>((resolve) => setTimeout(resolve, 700));
      const second = resultPolls();
      expect(second.length).toBe(1);
      second[0].flush({ status: 'done', results: [{ id: 1, score: 0.8 }], threshold: 0.5 });
      expect(component.sortState.sortBusy).toBe(false);
      expect(component.sortState.sortStatus).toBe('');
    });

    it('ends the run when the result endpoint reports the job errored', () => {
      startRunningJob();
      // 500 is how the endpoint reports a failed job (there is no `error`
      // status in a 200 body), so it is terminal, not a blip to ride out.
      resultPolls()[0].flush({ message: 'boom' }, { status: 500, statusText: 'Server Error' });

      expect(component.sortState.sortBusy).toBe(false);
      expect(component.sortState.sortStatus).toBe('Training failed');
    });

    it('ends the run when the job is no longer known to the backend', () => {
      startRunningJob();
      // 404 means the job was evicted or never existed; polling it forever
      // would just spin the panel.
      resultPolls()[0].flush({ message: 'Not Found' }, { status: 404, statusText: 'Not Found' });

      expect(component.sortState.sortBusy).toBe(false);
      expect(component.sortState.sortStatus).toBe('Training job expired');
    });

    it('reports a cancelled job', () => {
      startRunningJob();
      resultPolls()[0].flush({ status: 'cancelled' });

      expect(component.sortState.sortBusy).toBe(false);
      expect(component.sortState.sortStatus).toBe('Cancelled');
    });
  });
});
