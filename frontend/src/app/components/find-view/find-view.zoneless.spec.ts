import { ComponentFixture, TestBed } from '@angular/core/testing';

import { HttpTestingController } from '@angular/common/http/testing';
import { provideRouter, Router } from '@angular/router';
import { Subject } from 'rxjs';

import { FindViewComponent } from './find-view.component';
import { ActiveContextService } from '../../services/active-context.service';
import { PairRecoveryService } from '../../services/pair-recovery.service';
import { SortStateService } from '../../services/sort-state.service';
import { BrowseSubsetService } from '../../services/browse-subset.service';
import { MediaPrefetchService } from '../../services/media-prefetch.service';
import { MediaStateService } from '../../services/media-state.service';
import { VoteStateService } from '../../services/vote-state.service';
import { VoteHistoryService } from '../../services/vote-history.service';
import { KeyboardService } from '../../services/keyboard.service';
import { AutoFindSetupService } from '../../services/autofind-setup.service';
import { ToastService } from '../../services/toast.service';
import { configureZoneless } from '../../testing/zoneless-testbed';
import { settleResource, settleZoneless } from '../../testing/settle-resource';
import { provideHttpTesting } from '../../testing/test-providers';
import { BALANCE_STATES, lineBalance, wireBalance } from '../../testing/line-balance';
import { wireLineTest, wireTest, wireVotes } from '../../testing/line-test';

/** Both side panels open: the layout these specs were written against. The
 *  folds, and their hidden default, have their own specs (#4673). */
const PANELS_OPEN = { hide_left_panel: false, hide_right_panel: false };

/**
 * Settle a view whose Autopilot tab holds a centre panel (#5502): the panel
 * starts a tick after it is made, and its `init` loads (settings, media types,
 * embedders) keep the view unstable until they are answered.
 */
async function settleWithPanel(fixture: ComponentFixture<unknown>, httpMock: HttpTestingController): Promise<void> {
  for (let i = 0; i < 2; i++) {
    await settleResource();
    httpMock.match('/api/settings').forEach((req) => req.flush({ volume: 0.8, ...PANELS_OPEN }));
    httpMock.match('/api/media-types').forEach((req) => req.flush({ media_types: [] }));
    httpMock.match('/api/embedders').forEach((req) => req.flush([]));
    httpMock.match('/api/medias/batch').forEach((req) => req.flush([]));
  }
  await settleZoneless(fixture);
}

/**
 * Zoneless staleness canary for the Find view.
 * Phase 2.5 signalized find-view's own subscribe/effect
 * written template-bound state (`datasetName`, `gridGoalWidthLeft`, …, and the
 * `unverifiedSortOrder` computed) AND signalized the shared SortStateService /
 * VoteStateService it binds, so its `sortState.sortBusy`-style getter bindings
 * repaint under zoneless with no per-consumer bridge.
 *
 * Both tests run under a zoneless `TestBed`, drive state through the *production
 * channel* with NO manual `detectChanges()`, then assert on the rendered DOM:
 *  - the dataset name written from the un-bound `/api/dataset/status` subscribe
 *    (a local signal), and
 *  - the scoring overlay gated on `@if (sortState.sortBusy)`, driven by a
 *    `SortStateService` setter — proving the signal-backed service repaints a
 *    getter-bound view (the Phase 2.5 win).
 */
describe('FindViewComponent (zoneless canary)', () => {
  let fixture: ComponentFixture<FindViewComponent>;
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await configureZoneless({
      imports: [FindViewComponent],
      providers: [...provideHttpTesting(), provideRouter([])],
    }).compileComponents();

    fixture = TestBed.createComponent(FindViewComponent);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    // `fixture.destroy()` runs the component's own `ngOnDestroy` *and*
    // destroys the component-provided `PairScopeService`, which is what
    // cancels the in-flight pair-scoped requests (a bare `ngOnDestroy()` call
    // no longer does — the view stopped firing the scope by hand). Destroy
    // first, then drain; a cancelled request cannot be flushed.
    fixture.destroy();
    httpMock.match(() => true).forEach((req) => {
      if (!req.cancelled) req.flush([]);
    });
  });

  // Drain find-view's init loads, holding back only the dataset-status response
  // that the first test asserts. The medias/settings reads ride promise-based
  // `rxResource` loaders that issue their GET on a microtask, so drain with
  // `settleResource()` (NOT `whenStable()`, which deadlocks on a loading
  // resource) across a few cycles.
  async function flushInit(): Promise<void> {
    TestBed.tick();
    for (let i = 0; i < 3; i++) {
      await settleResource();
      httpMock.match('/api/medias/ids').forEach((req) =>
        req.flush([{ id: 1, media_type: 'audio' }]),
      );
      httpMock.match('/api/votes?scope=verified').forEach((req) =>
        req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
      );
      httpMock.match('/api/settings').forEach((req) => req.flush({ volume: 0.8, ...PANELS_OPEN }));
      httpMock.match('/api/balance').forEach((req) => req.flush({ beta: 1 }));
      httpMock.match('/api/media-types').forEach((req) => req.flush({ media_types: [] }));
      httpMock.match('/api/embedders').forEach((req) => req.flush([]));
    }
  }

  it('renders the dataset name pushed from the /api/dataset/status subscribe, no manual detectChanges', async () => {
    await flushInit();
    await settleZoneless(fixture);

    expect(fixture.nativeElement.querySelector('.dataset-name')).toBeNull();

    // Production channel: the un-bound dataset-status subscribe writes the
    // `datasetName` signal.
    httpMock.expectOne('/api/dataset/status').flush({ display_name: 'Find Canary' });
    await settleZoneless(fixture);

    const nameEl = fixture.nativeElement.querySelector('.dataset-name');
    expect(nameEl).not.toBeNull();
    expect(nameEl!.textContent).toContain('Find Canary');
  });

  it('toggles the scoring overlay from a SortStateService setter, no manual detectChanges', async () => {
    await flushInit();
    httpMock.match('/api/dataset/status').forEach((req) => req.flush({ display_name: 'x' }));
    await settleZoneless(fixture);

    const sortState = TestBed.inject(SortStateService);
    // Not busy after init → the `@if (sortState.sortBusy)` overlay is absent.
    expect(fixture.nativeElement.querySelector('.find-wait-overlay')).toBeNull();

    // A signal-backed service setter, called outside any bound handler, must
    // schedule CD for the getter-bound `@if` — that is the Phase 2.5 guarantee.
    sortState.setSortBusy(true);
    await settleZoneless(fixture);
    expect(fixture.nativeElement.querySelector('.find-wait-overlay')).not.toBeNull();

    sortState.setSortBusy(false);
    await settleZoneless(fixture);
    expect(fixture.nativeElement.querySelector('.find-wait-overlay')).toBeNull();
  });

  // O12 (issue #2373): at 1000+ items the scoring overlay must surface real
  // progress — a determinate bar plus a thousands-separated "N / total" count
  // and an ETA chip — through the same SortStateService setters the find$ SSE
  // subscription writes. Verified live against a 1,200-item dataset; a warm
  // run finishes sub-second, so this pins the template contract the live run
  // is too fast to observe.
  it('renders a determinate bar, formatted count, and ETA for a large-dataset scoring run', async () => {
    await flushInit();
    httpMock.match('/api/dataset/status').forEach((req) => req.flush({ display_name: 'x' }));
    await settleZoneless(fixture);

    const sortState = TestBed.inject(SortStateService);
    sortState.setSortBusy(true);
    sortState.setSortStatus('Scoring 1200 items…');
    sortState.setSortProgress(476, 1200, 0.79, 42);
    await settleZoneless(fixture);

    const overlay = fixture.nativeElement.querySelector('.find-wait-overlay');
    expect(overlay).not.toBeNull();
    // The whole-job `overall` fraction drives a determinate bar.
    const track = overlay!.querySelector('[role="progressbar"]') as HTMLElement;
    expect(track.getAttribute('aria-valuenow')).toBe('0.79');
    expect(track.getAttribute('aria-valuemax')).toBe('1');
    const fill = overlay!.querySelector('.progress-fill') as HTMLElement;
    expect(fill.className).not.toContain('indeterminate');
    // The count renders with a thousands separator so 1200 reads as 1,200.
    expect(overlay!.querySelector('.find-wait-count')!.textContent).toContain('476 / 1,200');
    expect(overlay!.querySelector('.find-wait-eta')!.textContent).toContain('sec');
  });

  // Find/Train share the singleton SortStateService, so a fresh entry still
  // holds the previous session's ranking. Against a smaller dataset those stale
  // ids fire a storm of image 404s; ngOnInit resets the ranking before loading.
  it('clears the previous session ranking on a fresh entry', async () => {
    const sortState = TestBed.inject(SortStateService);
    // Seed a ranking from a "previous" (larger) dataset before ngOnInit runs.
    sortState.setSortResults([{ id: 999, score: 0.9 }], 0.5);
    expect(sortState.sortOrder?.length).toBe(1);

    await flushInit();
    httpMock.match('/api/dataset/status').forEach((req) => req.flush({ display_name: 'x' }));
    await settleZoneless(fixture);

    // Reset happened before loadMedias(), so no stale id survives to fire a 404.
    expect(sortState.sortOrder ?? []).toEqual([]);
  });

  // Returning from the Browser is the exception: the preserved ranking and the
  // just-recorded verifications are exactly what we keep, so the reset is
  // skipped.
  it('preserves the ranking when returning from the Browser', async () => {
    const sortState = TestBed.inject(SortStateService);
    const browseSubset = TestBed.inject(BrowseSubsetService);
    sortState.setSortResults([{ id: 999, score: 0.9 }], 0.5);
    browseSubset.markReturningToFind();

    await flushInit();
    httpMock.match('/api/dataset/status').forEach((req) => req.flush({ display_name: 'x' }));
    await settleZoneless(fixture);

    expect(sortState.sortOrder?.map((s) => s.id)).toEqual([999]);
  });
});

/**
 * Issue #2921: a find-label scoring run outlives the pair it was started for.
 * Scoring takes minutes on a large dataset, so switching the active
 * (dataset, detector) pair mid-run used to leave two live subscriptions racing:
 * whichever landed last installed its ranking + threshold into the *active*
 * context, and `advanceToBoundary()` then selected a media id that need not
 * exist in the new dataset. Even the old response landing first was harmful —
 * its `finalize()` dropped the wait overlay while the new run was still going.
 * The run is now scoped to the pair (`PairScopeService`), so a switch tears it down.
 */
describe('FindViewComponent (pair-switch supersession)', () => {
  let fixture: ComponentFixture<FindViewComponent>;
  let httpMock: HttpTestingController;
  let activeContext: ActiveContextService;
  let pairReloaded: Subject<void>;

  beforeEach(async () => {
    pairReloaded = new Subject<void>();
    await configureZoneless({
      imports: [FindViewComponent],
      providers: [
        ...provideHttpTesting(),
        provideRouter([]),
        { provide: PairRecoveryService, useValue: { reloaded$: pairReloaded.asObservable() } },
      ],
    }).compileComponents();

    activeContext = TestBed.inject(ActiveContextService);
    // A detector must be active before ngOnInit or `runFindLabel` no-ops. Set
    // it *before* creating the component so the pair$ replay this seeds is the
    // subscription's skipped first emission, not a spurious reload.
    activeContext.setActivePair('ds1', 'det1');

    fixture = TestBed.createComponent(FindViewComponent);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    // `fixture.destroy()` runs the component's own `ngOnDestroy` *and*
    // destroys the component-provided `PairScopeService`, which is what
    // cancels the in-flight pair-scoped requests (a bare `ngOnDestroy()` call
    // no longer does — the view stopped firing the scope by hand). Destroy
    // first, then drain; a cancelled request cannot be flushed.
    fixture.destroy();
    httpMock.match(() => true).forEach((req) => {
      // The blur poll reads `{ids}`: a bare `[]` throws in its signature.
      if (!req.cancelled) req.flush(req.request.url === '/api/medias/blurred' ? { ids: [] } : []);
    });
  });

  // Same drain as the canary above, plus the dataset-status read (no assertion
  // rides it here). The dataset is *images*: this spec is the only find-view
  // one that installs a ranking, which auto-selects the top item into the
  // centre viewer — and the audio player's waveform-decode path needs Web Audio,
  // which jsdom does not implement.
  async function flushInit(): Promise<void> {
    TestBed.tick();
    for (let i = 0; i < 3; i++) {
      await settleResource();
      httpMock.match('/api/medias/ids').forEach((req) =>
        req.flush([{ id: 1, media_type: 'image' }]),
      );
      httpMock.match('/api/votes?scope=verified').forEach((req) =>
        req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
      );
      httpMock.match('/api/settings').forEach((req) => req.flush({ volume: 0.8, ...PANELS_OPEN }));
      httpMock.match('/api/balance').forEach((req) => req.flush({ beta: 1 }));
      httpMock.match('/api/media-types').forEach((req) => req.flush({ media_types: [] }));
      httpMock.match('/api/embedders').forEach((req) => req.flush([]));
      httpMock.match('/api/dataset/status').forEach((req) => req.flush({ display_name: 'ds' }));
    }
  }

  it('cancels the previous pair\'s scoring run and keeps the overlay on the new one', async () => {
    const sortState = TestBed.inject(SortStateService);
    await flushInit();
    await settleZoneless(fixture);

    // Pair one's scoring run is in flight behind the wait overlay.
    const staleScore = httpMock.expectOne('/api/find-label');
    expect(staleScore.cancelled).toBe(false);
    expect(sortState.sortBusy).toBe(true);

    // The user switches pair while that run is still going.
    activeContext.setActivePair('ds2', 'det2');

    // The stale run is aborted client-side, so its ranking can never land in
    // the new context — and its finalize() did not drop the overlay, because
    // the fresh run re-armed it.
    expect(staleScore.cancelled).toBe(true);
    expect(sortState.sortBusy).toBe(true);

    // Only the new pair's ranking is installed.
    const freshScore = httpMock.expectOne('/api/find-label');
    freshScore.flush({ results: [{ id: 1, score: 0.9 }], threshold: 0.5 });
    await flushInit();
    await settleZoneless(fixture);

    expect(sortState.sortOrder?.map((s) => s.id)).toEqual([1]);
    expect(sortState.threshold).toBe(0.5);
    expect(sortState.sortBusy).toBe(false);
  });

  // #5155: a restart takes the backend's session state with it, so once the
  // lost pair is loaded again Tune re-scores it as on a switch.
  it('cancels the scoring run and scores again when the lost pair is loaded again', async () => {
    await flushInit();
    await settleZoneless(fixture);
    const staleScore = httpMock.expectOne('/api/find-label');

    pairReloaded.next();

    expect(staleScore.cancelled).toBe(true);
    expect(activeContext.datasetId).toBe('ds1');
    expect(httpMock.match('/api/find-label').length).toBe(1);
  });

  // #4555: Tune opens on the Autopilot tab, and the test of the line starts
  // the moment the scoring pass lands, with no click. It used to wait for one:
  // the pass's `finalize` (which drops the busy flag) runs only after its
  // `next` returns, so the start, asked for from `next`, still saw the pass
  // busy and stood down, and the stage sat at "Drawing picks…".
  it('starts the test of the line as soon as the scoring pass lands', async () => {
    await flushInit();
    await settleZoneless(fixture);

    httpMock.expectNone('/api/line-test/start');
    httpMock.expectOne('/api/find-label').flush({ results: [{ id: 1, score: 0.9 }], threshold: 0.5 });

    httpMock.expectOne('/api/line-test/start');
  });

  // #5730: the detector was used on another dataset after the pass, which
  // drops the pass server-side, and the start answers `find_pass_missing`.
  // Tune scores again and says why, rather than leaving a dead-end 409; a
  // second loss stops there, with the stage's Score again as the way out.
  describe('when the server dropped the pass (#5730)', () => {
    const LOST = {
      code: 409,
      status: 'Conflict',
      message: 'Nothing to test: the detector was used on "photos" after this dataset was scored, which dropped its scores here. Score the dataset again.',
      error_code: 'find_pass_missing',
      used_on: 'photos',
    };
    const PASS = { results: [{ id: 1, score: 0.9 }], threshold: 0.5 };

    async function scoreAndLose(): Promise<void> {
      httpMock.expectOne('/api/find-label').flush(PASS);
      httpMock.expectOne('/api/line-test/start').flush(LOST, { status: 409, statusText: 'Conflict' });
      await settleZoneless(fixture);
    }

    it('scores again, says why, and starts the test on the new pass', async () => {
      await flushInit();
      await settleZoneless(fixture);
      const info = vi.spyOn(TestBed.inject(ToastService), 'info');

      await scoreAndLose();

      expect(info).toHaveBeenCalledWith(
        expect.objectContaining({ message: 'Scoring again', detail: expect.stringContaining('used on "photos"') }),
      );
      httpMock.expectOne('/api/find-label').flush(PASS);
      httpMock.expectOne('/api/line-test/start').flush(wireLineTest(wireTest({ picks: [1] })));
      await settleWithPanel(fixture, httpMock);
      expect(fixture.componentInstance.lineTest.lostPass()).toBeNull();
    });

    it('stops at a second loss, and Score again scores once more', async () => {
      await flushInit();
      await settleZoneless(fixture);

      await scoreAndLose();
      await scoreAndLose();

      httpMock.expectNone('/api/find-label');
      expect(fixture.componentInstance.lineTest.lostPass()?.usedOn).toBe('photos');
      const button = Array.from(fixture.nativeElement.querySelectorAll('vt-line-test-stage button') as NodeListOf<HTMLButtonElement>)
        .find((b) => b.textContent?.trim() === 'Score again');
      expect(button).toBeDefined();
      expect(fixture.nativeElement.querySelector('vt-line-test-stage')?.textContent).toContain('used on "photos"');

      button!.click();
      httpMock.expectOne('/api/find-label');
    });

    it('re-scores again after a test started on the new pass is lost later', async () => {
      await flushInit();
      await settleZoneless(fixture);

      await scoreAndLose();
      httpMock.expectOne('/api/find-label').flush(PASS);
      httpMock.expectOne('/api/line-test/start').flush(wireLineTest(wireTest({ picks: [1] })));
      await settleWithPanel(fixture, httpMock);

      // The pass is dropped again mid-test: the vote answers find_pass_missing.
      fixture.componentInstance.lineTest.vote('good', 1);
      httpMock.expectOne('/api/line-test/votes').flush(LOST, { status: 409, statusText: 'Conflict' });
      await settleZoneless(fixture);

      httpMock.expectOne('/api/find-label');
    });
  });

  // #4643: under the label quota the pass is the Goods' centroid, and the left
  // panel says so on both tabs, with the labels still owed.
  it("says when the pass was the Goods' centroid", async () => {
    await flushInit();
    await settleZoneless(fixture);

    httpMock.expectOne('/api/find-label').flush({
      results: [{ id: 1, score: 0.9 }],
      threshold: 0.5,
      label_quota: {
        tier: 'centroid', n_good: 1, n_bad: 0, goods_owed: 2, bads_owed: 4, good_quota: 3, bad_quota: 4, dry_bad_quota: 16,
        hold_labels: 30, hold_owed: 0,
      },
    });
    httpMock.match('/api/line-test/start').forEach((req) => req.flush({}));
    await settleZoneless(fixture);

    expect(fixture.componentInstance.detectorNote()).toContain('2 more Goods and 4 more Bads');
    const note = fixture.nativeElement.querySelector('.find-detector-note');
    expect(note?.textContent).toContain("Goods' centroid");
  });

  // #4758: a detector made from a typed query is that query's own set under the
  // quota, from before its first label, and the left panel says so.
  it('says when the pass was the typed query', async () => {
    await flushInit();
    await settleZoneless(fixture);

    httpMock.expectOne('/api/find-label').flush({
      results: [{ id: 1, score: 0.9 }],
      threshold: 0.5,
      label_quota: {
        tier: 'query', n_good: 0, n_bad: 0, goods_owed: 3, bads_owed: 4, good_quota: 3, bad_quota: 4, dry_bad_quota: 16,
        hold_labels: 30, hold_owed: 0,
      },
    });
    httpMock.match('/api/line-test/start').forEach((req) => req.flush({}));
    await settleZoneless(fixture);

    expect(fixture.componentInstance.detectorNote()).toContain('3 more Goods and 4 more Bads');
    const note = fixture.nativeElement.querySelector('.find-detector-note');
    expect(note?.textContent).toContain("the detector's typed query");
    expect(note?.textContent).not.toContain('centroid');
  });

  // The balance POST is deferred until the picker settles (issue #2973), and
  // that settle window is inside the pair scope too: a pick the user abandons
  // by switching pair must never be written into the pair they switched *to*,
  // whose own balance the reload has just re-seeded.
  it('drops a pending balance POST when the pair switches first', async () => {
    await flushInit();
    // Land the first pair's ranking so the picker isn't disabled by sortBusy.
    httpMock
      .expectOne('/api/find-label')
      .flush({ results: [{ id: 1, score: 0.9 }], threshold: 0.5 });
    await flushInit();
    await settleZoneless(fixture);

    vi.useFakeTimers();
    try {
      fixture.componentInstance.onBetaChange(0.5);
      // Still inside the settle window when the user switches pair.
      vi.advanceTimersByTime(50);
      activeContext.setActivePair('ds2', 'det2');
      vi.advanceTimersByTime(1000);

      httpMock.expectNone((req) => req.url === '/api/balance' && req.method === 'POST');
    } finally {
      vi.useRealTimers();
    }
  });
});

/**
 * Issue #2973, carried over from the Inclusion slider to the precision floor
 * (#4246) and on to the balance (#4413): the picker emits a `change` per arrow
 * key, so walking the balances would leave several `POST /api/balance`
 * requests in flight at once, each installing its own threshold on arrival. A
 * slow response for a balance the user had already moved past could land
 * *last* and overwrite the newer threshold, snapping the green/red line (and
 * the left/right split) back to a balance that was no longer selected — with
 * nothing to re-reconcile it until the next pick. Picks funnel through one
 * debounced `switchMap` pipeline, so only the settled balance is sent and only
 * its response is applied.
 */
describe('FindViewComponent (balance supersession)', () => {
  let fixture: ComponentFixture<FindViewComponent>;
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await configureZoneless({
      imports: [FindViewComponent],
      providers: [...provideHttpTesting(), provideRouter([])],
    }).compileComponents();

    fixture = TestBed.createComponent(FindViewComponent);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    vi.useRealTimers();
    // `fixture.destroy()` runs the component's own `ngOnDestroy` *and*
    // destroys the component-provided `PairScopeService`, which is what
    // cancels the in-flight pair-scoped requests (a bare `ngOnDestroy()` call
    // no longer does — the view stopped firing the scope by hand). Destroy
    // first, then drain; a cancelled request cannot be flushed.
    fixture.destroy();
    httpMock.match(() => true).forEach((req) => {
      if (!req.cancelled) req.flush([]);
    });
  });

  // Same drain as the canary above; no pair is active, so `runFindLabel` no-ops
  // and the only /api/balance traffic afterwards is the picker's.
  async function flushInit(): Promise<void> {
    TestBed.tick();
    for (let i = 0; i < 3; i++) {
      await settleResource();
      httpMock.match('/api/medias/ids').forEach((req) =>
        req.flush([{ id: 1, media_type: 'audio' }]),
      );
      httpMock.match('/api/votes?scope=verified').forEach((req) =>
        req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
      );
      httpMock.match('/api/settings').forEach((req) => req.flush({ volume: 0.8, ...PANELS_OPEN }));
      httpMock.match('/api/balance').forEach((req) => req.flush({ beta: 1 }));
      httpMock.match('/api/media-types').forEach((req) => req.flush({ media_types: [] }));
      httpMock.match('/api/embedders').forEach((req) => req.flush([]));
      httpMock.match('/api/dataset/status').forEach((req) => req.flush({ display_name: 'ds' }));
    }
  }

  /** Seed a ranking so a returned threshold has an order to be installed against. */
  function seedRanking(): SortStateService {
    const sortState = TestBed.inject(SortStateService);
    sortState.setSortResults([{ id: 1, score: 0.9 }], 0.5);
    return sortState;
  }

  it('coalesces a rapid walk through the balances into one POST for the settled one', async () => {
    await flushInit();
    await settleZoneless(fixture);
    const sortState = seedRanking();
    const component = fixture.componentInstance;

    vi.useFakeTimers();
    // Three balances in quick succession: the picker tracks every one of them...
    component.onBetaChange(2);
    vi.advanceTimersByTime(40);
    component.onBetaChange(1);
    vi.advanceTimersByTime(40);
    component.onBetaChange(0.5);
    expect(sortState.beta).toBe(0.5);
    // ...but nothing is sent until the picker settles.
    httpMock.expectNone('/api/balance');

    vi.advanceTimersByTime(200);
    const req = httpMock.expectOne('/api/balance');
    expect(req.request.body).toEqual({ beta: 0.5 });
    req.flush({ ...wireBalance('checked', { beta: 0.5 }), threshold: 0.7, n_returned: 1 });
    expect(sortState.threshold).toBe(0.7);
    expect(sortState.balance?.status).toBe('checked');
    expect(sortState.balance?.beta).toBe(0.5);
  });

  it('cancels a superseded POST so its stale threshold can never land', async () => {
    await flushInit();
    await settleZoneless(fixture);
    const sortState = seedRanking();
    const component = fixture.componentInstance;

    vi.useFakeTimers();
    component.onBetaChange(2);
    vi.advanceTimersByTime(200);
    // The first POST is still in flight (a slow re-cut server-side) when the
    // user picks another balance.
    const stale = httpMock.expectOne('/api/balance');
    expect(stale.cancelled).toBe(false);

    component.onBetaChange(0.5);
    vi.advanceTimersByTime(200);

    // switchMap aborted the superseded request, so its threshold has no
    // subscriber left to install it however late it resolves.
    expect(stale.cancelled).toBe(true);
    const fresh = httpMock.expectOne('/api/balance');
    expect(fresh.request.body).toEqual({ beta: 0.5 });
    fresh.flush({ ...wireBalance('checked', { beta: 0.5 }), threshold: 0.9, n_returned: 1 });
    expect(sortState.threshold).toBe(0.9);
  });

  it('keeps the ranking\'s token under the new line, for Collapse to photos (#4751)', async () => {
    await flushInit();
    await settleZoneless(fixture);
    const sortState = TestBed.inject(SortStateService);
    sortState.setSortResults([{ id: 1, score: 0.9 }], 0.5, null, 'find-tok');

    vi.useFakeTimers();
    fixture.componentInstance.onBetaChange(0.5);
    vi.advanceTimersByTime(200);
    httpMock.expectOne('/api/balance').flush({ ...wireBalance('checked', { beta: 0.5 }), threshold: 0.7, n_returned: 1 });
    expect(sortState.threshold).toBe(0.7);
    expect(sortState.sortToken).toBe('find-tok');
  });

  it('keeps posting after a failed pick', async () => {
    await flushInit();
    await settleZoneless(fixture);
    const sortState = seedRanking();
    const component = fixture.componentInstance;

    vi.useFakeTimers();
    component.onBetaChange(1);
    vi.advanceTimersByTime(200);
    httpMock
      .expectOne('/api/balance')
      .flush({ message: 'boom' }, { status: 500, statusText: 'Server Error' });

    // The error is swallowed per-request, so the shared pipeline survives it.
    component.onBetaChange(2);
    vi.advanceTimersByTime(200);
    const retry = httpMock.expectOne('/api/balance');
    expect(retry.request.body).toEqual({ beta: 2 });
    retry.flush({ ...wireBalance('checked', { beta: 2 }), threshold: 0.6, n_returned: 1 });
    expect(sortState.threshold).toBe(0.6);
  });

  it('sends nothing while the detector is still scoring', async () => {
    await flushInit();
    await settleZoneless(fixture);
    const sortState = seedRanking();
    sortState.setSortBusy(true);

    vi.useFakeTimers();
    fixture.componentInstance.onBetaChange(0.5);
    vi.advanceTimersByTime(1000);
    httpMock.expectNone('/api/balance');
    expect(sortState.beta).toBe(1);
  });
});

/**
 * #3896 in Find: the boundary walk advances only once the vote POST is back,
 * the same shape as the Train view, so it warms the next images the same way.
 */
describe('FindViewComponent prefetching the next review images (#3896)', () => {
  let fixture: ComponentFixture<FindViewComponent>;
  let httpMock: HttpTestingController;
  let prefetch: ReturnType<typeof vi.spyOn>;

  // Descending by score; the cutoff at 0.5 sits between ids 2 and 3.
  const ranking = [
    { id: 1, score: 0.9 },
    { id: 2, score: 0.6 },
    { id: 3, score: 0.4 },
    { id: 4, score: 0.2 },
  ];
  const url = (id: number) =>
    TestBed.inject(ActiveContextService).mediaUrl(`/api/medias/${id}/image`);
  const lastCall = () => prefetch.mock.calls[prefetch.mock.calls.length - 1];

  beforeEach(async () => {
    await configureZoneless({
      imports: [FindViewComponent],
      providers: [...provideHttpTesting(), provideRouter([])],
    }).compileComponents();
    fixture = TestBed.createComponent(FindViewComponent);
    httpMock = TestBed.inject(HttpTestingController);
    prefetch = vi.spyOn(TestBed.inject(MediaPrefetchService), 'prefetch');

    TestBed.tick();
    for (let i = 0; i < 3; i++) {
      await settleResource();
      httpMock
        .match('/api/medias/ids')
        .forEach((req) => req.flush(ranking.map(({ id }) => ({ id, media_type: 'image' }))));
      httpMock.match('/api/votes?scope=verified').forEach((req) =>
        req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
      );
      httpMock.match('/api/settings').forEach((req) => req.flush({ volume: 0.8, ...PANELS_OPEN }));
      httpMock.match('/api/balance').forEach((req) => req.flush({ beta: 1 }));
      httpMock.match('/api/media-types').forEach((req) => req.flush({ media_types: [] }));
      httpMock.match('/api/embedders').forEach((req) => req.flush([]));
    }
    httpMock.match('/api/dataset/status').forEach((req) => req.flush({ display_name: 'x' }));
    await settleZoneless(fixture);
  });

  afterEach(() => {
    fixture.destroy();
    TestBed.inject(VoteStateService).stopPolling();
    httpMock.match(() => true).forEach((req) => {
      if (!req.cancelled) req.flush([]);
    });
  });

  /** The boundary walk is the Review tab's queue; Autopilot warms the test's round. */
  const toReview = () => fixture.componentInstance.onFindTabChange('review');

  it('warms the next two items of the boundary walk, alternating sides', () => {
    toReview();
    TestBed.inject(SortStateService).setSortResults(ranking, 0.5);
    // The walk's seed is the marginal positive, so `below` is served next.
    TestBed.inject(MediaStateService).selectMedia(2);
    // Mirror what advanceToBoundary leaves behind after taking `above`.
    (fixture.componentInstance as unknown as { nextFindSide: string }).nextFindSide = 'below';
    TestBed.tick();

    expect(lastCall()).toEqual([[url(3), url(1)], [url(2)]]);
  });

  it('retargets when an item is verified with the same item on screen', () => {
    toReview();
    TestBed.inject(SortStateService).setSortResults(ranking, 0.5);
    TestBed.inject(MediaStateService).selectMedia(2);
    (fixture.componentInstance as unknown as { nextFindSide: string }).nextFindSide = 'below';
    TestBed.tick();

    TestBed.inject(VoteStateService).setOptimisticVerified(3, true);
    TestBed.tick();

    expect(lastCall()).toEqual([[url(4), url(1)], [url(2)]]);
  });

  it('retargets when the cutoff moves', () => {
    toReview();
    const sortState = TestBed.inject(SortStateService);
    sortState.setSortResults(ranking, 0.5);
    TestBed.inject(MediaStateService).selectMedia(2);
    (fixture.componentInstance as unknown as { nextFindSide: string }).nextFindSide = 'below';
    TestBed.tick();

    // A balance change re-thresholds with 2 still on screen. Cut at 0.3:
    // above = {1, 2, 3}, below = {4}. `below` first → 4, then the nearest item
    // above the line that is not on screen → 3.
    sortState.setSortResults(ranking, 0.3);
    TestBed.tick();

    expect(lastCall()).toEqual([[url(4), url(3)], [url(2)]]);
  });

  // #5099: the Tune autopilot shows the round's picks one at a time, and used
  // to fetch each only once it was on screen.
  it("warms the test's next two unvoted picks on the Autopilot tab, and moves on with a vote", () => {
    const lineTest = fixture.componentInstance.lineTest;
    lineTest.start();
    httpMock.expectOne('/api/line-test/start').flush(wireLineTest(wireTest({ picks: [3, 1, 4, 2] })));
    TestBed.tick();
    expect(lastCall()).toEqual([[url(1), url(4)], [url(3)]]);

    lineTest.vote('good');
    TestBed.tick();
    expect(lastCall()).toEqual([[url(4), url(2)], [url(1)]]);
    httpMock
      .expectOne('/api/line-test/votes')
      .flush(wireLineTest(wireTest({ picks: [1, 4, 2], labelled: 1, votes: wireVotes([3, 'good']) })));
  });

  // #5116: the round's last vote used to deal the next round, so its first
  // pick's fetch started with the user waiting on it.
  it('on the last pick of a round warms the next round both ways, then the way the vote went', () => {
    const lineTest = fixture.componentInstance.lineTest;
    lineTest.start();
    httpMock.expectOne('/api/line-test/start').flush(wireLineTest(wireTest({ picks: [3, 1] })));
    lineTest.vote('good');
    const ahead = { id: 1, good: [2, 4], bad: [4, 2] };
    httpMock
      .expectOne('/api/line-test/votes')
      .flush(wireLineTest(wireTest({ picks: [1], labelled: 1, ahead, votes: wireVotes([3, 'good']) })));
    TestBed.tick();
    expect(lastCall()).toEqual([[url(2), url(4)], [url(1)]]);

    lineTest.vote('bad');
    TestBed.tick();
    expect(lastCall()).toEqual([[url(4), url(2)], [url(1)]]);
    httpMock
      .expectOne('/api/line-test/votes')
      .flush(wireLineTest(wireTest({ picks: [4, 2], round: 2, labelled: 2, votes: wireVotes([3, 'good'], [1, 'bad']) })));
    TestBed.tick();
    expect(lineTest.currentId()).toBe(4);
    expect(lastCall()).toEqual([[url(2)], [url(4)]]);
  });

  it("has the next round's first pick warmed before the round is dealt (#5116)", async () => {
    // jsdom has no HTTP cache: a warm whose body was read to the end stands in
    // for an image the browser now holds.
    const warmed: string[] = [];
    vi.stubGlobal('fetch', (target: string) =>
      Promise.resolve({
        ok: true,
        blob: () => {
          warmed.push(target);
          return Promise.resolve({ size: 1 });
        },
      }),
    );
    const settle = async () => {
      for (let i = 0; i < 12; i++) await Promise.resolve();
    };
    try {
      const lineTest = fixture.componentInstance.lineTest;
      lineTest.start();
      httpMock.expectOne('/api/line-test/start').flush(wireLineTest(wireTest({ picks: [3, 1] })));
      lineTest.vote('good');
      const ahead = { id: 1, good: [2, 4], bad: [4, 2] };
      httpMock
        .expectOne('/api/line-test/votes')
        .flush(wireLineTest(wireTest({ picks: [1], labelled: 1, ahead, votes: wireVotes([3, 'good']) })));
      await settleWithPanel(fixture, httpMock);
      await settle();
      // On the round's last pick, before the vote that deals the next round.
      expect(warmed).toContain(url(2));

      lineTest.vote('good');
      httpMock
        .expectOne('/api/line-test/votes')
        .flush(wireLineTest(wireTest({ picks: [2, 4], round: 2, labelled: 2, votes: wireVotes([3, 'good'], [1, 'good']) })));
      await settleWithPanel(fixture, httpMock);
      expect(lineTest.currentId()).toBe(2);
      // And the viewer shows it from that same URL, so the cache answers it.
      const srcs = [...(fixture.nativeElement as HTMLElement).querySelectorAll('img')].map((img) =>
        img.getAttribute('src'),
      );
      expect(srcs).toContain(url(2));
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('warms nothing of the boundary walk while the Autopilot tab is up', () => {
    TestBed.inject(SortStateService).setSortResults(ranking, 0.5);
    TestBed.inject(MediaStateService).selectMedia(2);
    TestBed.tick();
    expect(lastCall()).toEqual([[], []]);
  });
});

/**
 * #5099: in Find, `/api/votes` carries every item's presumed label, megabytes
 * on a large dataset. Only the Review tab shows the piles, so only it polls
 * them, and no single vote re-reads them.
 */
describe('FindViewComponent reading the vote piles (#5099)', () => {
  let fixture: ComponentFixture<FindViewComponent>;
  let httpMock: HttpTestingController;
  let voteState: VoteStateService;

  beforeEach(async () => {
    await configureZoneless({
      imports: [FindViewComponent],
      providers: [...provideHttpTesting(), provideRouter([])],
    }).compileComponents();
    voteState = TestBed.inject(VoteStateService);
    vi.spyOn(voteState, 'loadVotes');
    vi.spyOn(voteState, 'startPolling');
    vi.spyOn(voteState, 'stopPolling');
    fixture = TestBed.createComponent(FindViewComponent);
    httpMock = TestBed.inject(HttpTestingController);

    TestBed.tick();
    for (let i = 0; i < 3; i++) {
      await settleResource();
      httpMock.match('/api/medias/ids').forEach((req) => req.flush([{ id: 1, media_type: 'image' }]));
      httpMock.match('/api/votes?scope=verified').forEach((req) =>
        req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
      );
      httpMock.match('/api/settings').forEach((req) => req.flush({ volume: 0.8, ...PANELS_OPEN }));
      httpMock.match('/api/balance').forEach((req) => req.flush({ beta: 1 }));
      httpMock.match('/api/media-types').forEach((req) => req.flush({ media_types: [] }));
      httpMock.match('/api/embedders').forEach((req) => req.flush([]));
    }
    httpMock.match('/api/dataset/status').forEach((req) => req.flush({ display_name: 'x' }));
    await settleZoneless(fixture);
  });

  afterEach(() => {
    fixture.destroy();
    voteState.stopPolling();
    httpMock.match(() => true).forEach((req) => {
      if (!req.cancelled) req.flush([]);
    });
  });

  it('reads only the verified votes (#5115)', () => {
    vi.mocked(voteState.loadVotes).mockClear();
    fixture.componentInstance.onFindTabChange('review');
    expect(voteState.loadVotes).toHaveBeenCalledTimes(1);
    // The one-off read and the poll's first tick, both scoped.
    const reads = httpMock.match((req) => req.url === '/api/votes');
    expect(reads.length).toBeGreaterThan(0);
    for (const req of reads) {
      expect(req.request.urlWithParams).toBe('/api/votes?scope=verified');
      req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} });
    }
  });

  it('reads them once as the view opens on Autopilot, and does not poll them there', () => {
    expect(voteState.loadVotes).toHaveBeenCalledTimes(1);
    expect(voteState.startPolling).not.toHaveBeenCalled();
  });

  it('reads them afresh and polls them while Review is up, and stops on the way back', () => {
    vi.mocked(voteState.loadVotes).mockClear();
    fixture.componentInstance.onFindTabChange('review');
    expect(voteState.loadVotes).toHaveBeenCalledTimes(1);
    expect(voteState.startPolling).toHaveBeenCalledTimes(1);

    vi.mocked(voteState.stopPolling).mockClear();
    fixture.componentInstance.onFindTabChange('autopilot');
    expect(voteState.stopPolling).toHaveBeenCalledTimes(1);
  });

  it("does not re-read them after a Review vote: the POST's reply and the verified move cover the item", () => {
    fixture.componentInstance.onFindTabChange('review');
    vi.mocked(voteState.loadVotes).mockClear();
    voteState.applyOptimisticState(1, 'good');
    fixture.componentInstance.onMediaVoted({ id: 1, vote: 'good' });
    expect(voteState.loadVotes).not.toHaveBeenCalled();
    expect(voteState.verifiedIds.has(1)).toBe(true);
  });
});

/**
 * #4306: every boundary-walk advance flips which side of the cutoff it serves,
 * so re-running it on `↑` could never land back on the item `↓` left.
 */
describe('FindViewComponent ↓ then ↑ (#4306)', () => {
  let fixture: ComponentFixture<FindViewComponent>;
  let httpMock: HttpTestingController;

  // Descending by score; the cutoff at 0.5 sits between ids 2 and 3.
  const ranking = [
    { id: 1, score: 0.9 },
    { id: 2, score: 0.6 },
    { id: 3, score: 0.4 },
    { id: 4, score: 0.2 },
  ];

  beforeEach(async () => {
    await configureZoneless({
      imports: [FindViewComponent],
      providers: [...provideHttpTesting(), provideRouter([])],
    }).compileComponents();
    fixture = TestBed.createComponent(FindViewComponent);
    httpMock = TestBed.inject(HttpTestingController);

    TestBed.tick();
    for (let i = 0; i < 3; i++) {
      await settleResource();
      httpMock
        .match('/api/medias/ids')
        .forEach((req) => req.flush(ranking.map(({ id }) => ({ id, media_type: 'image' }))));
      httpMock.match('/api/votes?scope=verified').forEach((req) =>
        req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
      );
      httpMock.match('/api/settings').forEach((req) => req.flush({ volume: 0.8, ...PANELS_OPEN }));
      httpMock.match('/api/balance').forEach((req) => req.flush({ beta: 1 }));
      httpMock.match('/api/media-types').forEach((req) => req.flush({ media_types: [] }));
      httpMock.match('/api/embedders').forEach((req) => req.flush([]));
    }
    httpMock.match('/api/dataset/status').forEach((req) => req.flush({ display_name: 'x' }));
    await settleZoneless(fixture);
  });

  afterEach(() => {
    fixture.destroy();
    TestBed.inject(VoteStateService).stopPolling();
    httpMock.match(() => true).forEach((req) => {
      if (!req.cancelled) req.flush([]);
    });
  });

  it('returns to the item the walk started from, not the other side of the line', () => {
    const component = fixture.componentInstance;
    const selected = () => TestBed.inject(MediaStateService).selectedId();
    TestBed.inject(SortStateService).setSortResults(ranking, 0.5);
    // Verifying 2 (the marginal positive) advanced below the line, to 3; the
    // next advance would serve the positive side again.
    TestBed.inject(VoteStateService).setOptimisticVerified(2, true);
    TestBed.inject(VoteHistoryService).record(2);
    TestBed.inject(MediaStateService).selectMedia(3);
    (component as unknown as { nextFindSide: string }).nextFindSide = 'above';
    TestBed.tick();

    component.onNavigate('back');
    expect(selected()).toBe(2);
    component.onNavigate('forward');
    expect(selected()).toBe(3);

    // With no walk left to end, `↑` is the boundary walk again.
    component.onNavigate('forward');
    expect(selected()).toBe(1);
  });
});

/**
 * #4247, #4272, #4413: find-label returns the line of the set the balance
 * keeps, with the balance's state beside it (unchecked or checked). Every
 * consumer of the cut works on it the same in both states: the boundary walk,
 * the queue-empty state, and the positive sets behind Browse / To Dataset /
 * Export. Only the line's tooltip changes.
 */
describe('FindViewComponent in every balance state (#4247, #4272, #4413)', () => {
  let fixture: ComponentFixture<FindViewComponent>;
  let httpMock: HttpTestingController;
  let sortState: SortStateService;

  // Descending by score; the line at 0.5 sits between ids 2 and 3.
  const ranking = [
    { id: 1, score: 0.9 },
    { id: 2, score: 0.6 },
    { id: 3, score: 0.4 },
    { id: 4, score: 0.2 },
  ];

  /** The private consumers under test, reached the way the prefetch spec reaches `nextFindSide`. */
  type Consumers = {
    unverifiedGoodIds(): number[];
    goodIds(): number[];
    advanceToBoundary(): void;
    nextFindSide: string;
  };
  const view = () => fixture.componentInstance as unknown as Consumers;

  /** Drain the init loads for *ids*, all images (the viewer's audio path needs Web Audio). */
  async function flushInit(ids: number[]): Promise<void> {
    TestBed.tick();
    for (let i = 0; i < 3; i++) {
      await settleResource();
      httpMock.match('/api/medias/ids').forEach((req) => req.flush(ids.map((id) => ({ id, media_type: 'image' }))));
      httpMock.match('/api/votes?scope=verified').forEach((req) =>
        req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
      );
      httpMock.match('/api/settings').forEach((req) => req.flush({ volume: 0.8, ...PANELS_OPEN }));
      httpMock.match('/api/balance').forEach((req) => req.flush({ beta: 1 }));
      httpMock.match('/api/media-types').forEach((req) => req.flush({ media_types: [] }));
      httpMock.match('/api/embedders').forEach((req) => req.flush([]));
      httpMock.match('/api/dataset/status').forEach((req) => req.flush({ display_name: 'ds' }));
    }
  }

  async function setUp(withPair: boolean): Promise<void> {
    await configureZoneless({
      imports: [FindViewComponent],
      providers: [...provideHttpTesting(), provideRouter([])],
    }).compileComponents();
    // With a pair active `runFindLabel` scores on init; without one it no-ops
    // and the ranking is installed straight into the sort state, as the
    // prefetch spec above does.
    if (withPair) TestBed.inject(ActiveContextService).setActivePair('ds1', 'det1');
    fixture = TestBed.createComponent(FindViewComponent);
    httpMock = TestBed.inject(HttpTestingController);
    sortState = TestBed.inject(SortStateService);
  }

  afterEach(() => {
    vi.useRealTimers();
    fixture.destroy();
    TestBed.inject(VoteStateService).stopPolling();
    httpMock.match(() => true).forEach((req) => {
      if (!req.cancelled) req.flush([]);
    });
  });

  describe('a scoring pass', () => {
    beforeEach(() => setUp(true));

    it.each(BALANCE_STATES)('installs the line of the kept set with its state when %s', async (status) => {
      await flushInit([1]);
      httpMock.expectOne('/api/find-label').flush({
        ok: true,
        results: [{ id: 1, score: 0.9 }],
        sort_token: 'find-tok',
        threshold: 0.5,
        balance: wireBalance(status),
        good_count: 1,
        bad_count: 0,
        detector_name: 'det',
      });
      await flushInit([1]);
      await settleZoneless(fixture);

      expect(sortState.threshold).toBe(0.5);
      expect(sortState.balance?.status).toBe(status);
      expect(sortState.sortToken).toBe('find-tok');
      // The walk still seeds on the marginal positive. (One result draws no
      // line - nothing falls below it - so the label is pinned further down.)
      expect(TestBed.inject(MediaStateService).selectedId()).toBe(1);
    });
  });

  describe('the consumers of the cut', () => {
    beforeEach(async () => {
      await setUp(false);
      // Today's Find lives on the Review tab (#4524): the work queue and the piles.
      fixture.componentInstance.onFindTabChange('review');
      await flushInit(ranking.map(({ id }) => id));
      await settleZoneless(fixture);
    });

    it.each(BALANCE_STATES)('walk the boundary of the line when %s', (status) => {
      sortState.setSortResults(ranking, 0.5, lineBalance(status));
      const mediaState = TestBed.inject(MediaStateService);
      view().nextFindSide = 'above';
      view().advanceToBoundary();
      expect(mediaState.selectedId()).toBe(2);
      view().advanceToBoundary();
      expect(mediaState.selectedId()).toBe(3);
    });

    it.each(BALANCE_STATES)('empty the queue only once every item is verified, when %s', (status) => {
      sortState.setSortResults(ranking, 0.5, lineBalance(status));
      expect(fixture.componentInstance.queueEmpty()).toBe(false);
      const voteState = TestBed.inject(VoteStateService);
      ranking.forEach(({ id }) => voteState.setOptimisticVerified(id, true));
      expect(fixture.componentInstance.queueEmpty()).toBe(true);
    });

    it('count the unverified items on each face of the line for the right panel (#5115)', async () => {
      sortState.setSortResults(ranking, 0.5, lineBalance('unchecked'));
      expect(fixture.componentInstance.unverifiedCounts()).toEqual({ good: 2, bad: 2 });

      // A verified item leaves its face's count, whichever way it was voted.
      const voteState = TestBed.inject(VoteStateService);
      voteState.setOptimisticVerified(2, true);
      voteState.setOptimisticVerified(4, true);
      expect(fixture.componentInstance.unverifiedCounts()).toEqual({ good: 1, bad: 1 });

      // The counts follow the line, with no re-read of the votes.
      sortState.setSortResults(ranking, 0.3, lineBalance('unchecked'));
      expect(fixture.componentInstance.unverifiedCounts()).toEqual({ good: 2, bad: 0 });

      // And reach the panel: the Find piles carry no presumptions to count.
      await settleZoneless(fixture);
      const text = (fixture.nativeElement as HTMLElement).querySelector('vt-right-panel')!.textContent!;
      expect(text).toContain('2 Unverified Good');
      expect(text).toContain('0 Unverified Bad');
    });

    it('hand Browse / To Dataset / Export nothing before a scoring pass (#5115)', () => {
      expect(view().unverifiedGoodIds()).toEqual([]);
      expect(fixture.componentInstance.unverifiedCounts()).toEqual({ good: 0, bad: 0 });
    });

    it.each(BALANCE_STATES)('hand Browse / To Dataset / Export the positives above the line when %s', (status) => {
      sortState.setSortResults(ranking, 0.5, lineBalance(status));
      expect(view().unverifiedGoodIds()).toEqual([1, 2]);
      expect(view().goodIds()).toEqual([1, 2]);
    });

    it.each(BALANCE_STATES)('draw the line the same in the work queue when %s, naming the state only in its tooltip', async (status) => {
      sortState.setSortResults(ranking, 0.5, lineBalance(status));
      await settleZoneless(fixture);
      const el = fixture.nativeElement as HTMLElement;
      const line = el.querySelector('.media-threshold-line') as HTMLElement;
      expect(line).not.toBeNull();
      expect(line.className).toBe('media-threshold-line');
      expect(el.querySelector('.stripe-threshold')!.className).toBe('stripe-threshold');
      expect(line.textContent!.trim().toLowerCase()).toBe('threshold');
      expect(line.title).toContain(status === 'unchecked' ? 'Unchecked' : 'random picks');
    });

    it.each(BALANCE_STATES)('install the line and state a balance change returns when %s', (status) => {
      sortState.setSortResults(ranking, 0.5, lineBalance(status));
      vi.useFakeTimers();
      fixture.componentInstance.onBetaChange(0.5);
      vi.advanceTimersByTime(200);
      httpMock
        .expectOne((req) => req.url === '/api/balance' && req.method === 'POST')
        .flush({ ...wireBalance(status, { beta: 0.5 }), threshold: 0.5, n_returned: 2 });
      expect(sortState.threshold).toBe(0.5);
      expect(sortState.balance?.status).toBe(status);
      expect(sortState.balance?.beta).toBe(0.5);
    });

    it('move the line when a balance change keeps a larger set', () => {
      sortState.setSortResults(ranking, 0.5, lineBalance('unchecked'));
      vi.useFakeTimers();
      fixture.componentInstance.onBetaChange(2);
      vi.advanceTimersByTime(200);
      httpMock
        .expectOne((req) => req.url === '/api/balance' && req.method === 'POST')
        .flush({ ...wireBalance('checked', { beta: 2, count: 64 }), threshold: 0.3, n_returned: 3 });
      expect(sortState.threshold).toBe(0.3);
      expect(sortState.balance?.status).toBe('checked');
      expect(view().unverifiedGoodIds()).toEqual([1, 2, 3]);
    });

    it.each(BALANCE_STATES)('show the Threshold and this corpus\'s test state in the Find row, never Train\'s check, with no check button, when %s', async (status) => {
      sortState.setSortResults(ranking, 0.5, lineBalance(status));
      await settleZoneless(fixture);
      const row = (fixture.nativeElement as HTMLElement).querySelector('.find-balance-row')!;
      const text = row.querySelector('.balance-state')!.textContent!;
      // The state line reads the test of this corpus, or untested (#4524): Train's
      // check range measured the training corpus and would read as this one's.
      expect(text).toContain('Untested · top 2 kept');
      expect(text).not.toContain('Checked');
      // Find tests the balance Train set: it offers no spot check to set one (#4317).
      expect(row.querySelector('.balance-check-btn')).toBeNull();
    });

    it('shows the phase panel, the ordinary centre panel and the result on the Autopilot tab, with no ranked list, and the work queue on Review', async () => {
      sortState.setSortResults(ranking, 0.5, lineBalance('unchecked'));
      fixture.componentInstance.onFindTabChange('autopilot');
      // Entering Autopilot with a line drawn and no test starts one.
      httpMock.expectOne('/api/line-test/start').flush(wireLineTest(wireTest({ picks: [1, 2] })));
      await settleZoneless(fixture);
      const el = fixture.nativeElement as HTMLElement;
      expect(el.querySelector('vt-line-test-panel')).not.toBeNull();
      // The picks are voted as every other vote is (#5502): no stage, no prompt, no dots.
      expect(el.querySelector('vt-center-panel')).not.toBeNull();
      expect(el.querySelector('vt-line-test-stage')).toBeNull();
      expect(el.querySelector('.panel-center')!.textContent).not.toMatch(/Checking the|drawn at random/);
      expect(el.querySelector('vt-line-test-result')).not.toBeNull();
      expect(el.querySelector('vt-media-list')).toBeNull();
      expect(el.querySelector('vt-right-panel')).toBeNull();

      (el.querySelector('.left-tab[title^="Review"]') as HTMLButtonElement).click();
      await flushInit(ranking.map(({ id }) => id));
      await settleZoneless(fixture);
      expect(el.querySelector('vt-media-list')).not.toBeNull();
      expect(el.querySelector('vt-center-panel')).not.toBeNull();
      expect(el.querySelector('vt-right-panel')).not.toBeNull();
      expect(el.querySelector('vt-line-test-stage')).toBeNull();
      // The Stats modal is retired into the result pane (#4524).
      expect(el.querySelector('button[aria-label="Stats"]')).toBeNull();
    });

    it("has Toasty explain the first pick, then the verdict once the test is done (#4807)", async () => {
      sortState.setSortResults(ranking, 0.5, lineBalance('unchecked'));
      fixture.componentInstance.onFindTabChange('autopilot');
      httpMock.expectOne('/api/line-test/start').flush(wireLineTest(wireTest({ picks: [1, 2] })));
      await settleWithPanel(fixture, httpMock);
      const el = fixture.nativeElement as HTMLElement;
      const hint = () => el.querySelector('.panel-center vt-toasty-hint');
      expect(el.querySelector('vt-center-panel vt-toasty-hint')?.getAttribute('hintId')).toBe('test-vote');
      expect(hint()?.textContent).toContain('line with picks from both sides of it');

      // The first pick voted: the explanation has done its job.
      fixture.componentInstance.lineTest.response.set(
        wireLineTest(wireTest({ picks: [1, 2], labelled: 1 })),
      );
      await settleWithPanel(fixture, httpMock);
      expect(hint()).toBeNull();

      fixture.componentInstance.lineTest.response.set(wireLineTest(wireTest({ phase: 'done', picks: [] })));
      await settleWithPanel(fixture, httpMock);
      expect(hint()?.getAttribute('hintId')).toBe('test-done');
      expect(hint()?.textContent).toContain('Click Move to AutoFind');
      // The verdict and its exits are the stage's now (#5100), not the result pane's.
      expect(el.querySelector('vt-line-test-stage .verdict-card .exits')).not.toBeNull();
      expect(el.querySelector('vt-line-test-result .exits')).toBeNull();
    });

    it("has Toasty explain the Review tab until an item is checked (#4807)", async () => {
      sortState.setSortResults(ranking, 0.5, lineBalance('unchecked'));
      fixture.componentInstance.onFindTabChange('autopilot');
      httpMock.expectOne('/api/line-test/start').flush(wireLineTest(wireTest({ picks: [1, 2] })));
      await settleZoneless(fixture);
      expect(fixture.componentInstance.reviewHint()).toBe(false);

      fixture.componentInstance.onFindTabChange('review');
      await flushInit(ranking.map(({ id }) => id));
      await settleZoneless(fixture);
      expect(fixture.componentInstance.reviewHint()).toBe(true);
      const el = fixture.nativeElement as HTMLElement;
      expect(el.querySelector('vt-left-panel vt-toasty-hint')?.getAttribute('hintId')).toBe('review');

      fixture.componentInstance.voteState.setOptimisticVerified(1, true);
      await settleZoneless(fixture);
      expect(fixture.componentInstance.reviewHint()).toBe(false);
    });

    // #4555: Tune opens on Autopilot, whose centre panel comes and goes with
    // the test (#5502), so the one Review makes is not the one the view opened
    // with; each must be started (its settings, the shortcuts), or Review's
    // keys do nothing.
    it('starts each centre panel the Review tab makes, the shortcuts with it', async () => {
      const start = vi.spyOn(TestBed.inject(KeyboardService), 'start');
      sortState.setSortResults(ranking, 0.5, lineBalance('unchecked'));
      fixture.componentInstance.onFindTabChange('autopilot');
      httpMock.expectOne('/api/line-test/start').flush(wireLineTest(wireTest({ picks: [1, 2] })));
      await settleZoneless(fixture);
      start.mockClear();

      fixture.componentInstance.onFindTabChange('review');
      TestBed.tick();
      // The panel starts a tick after it is made; its own loads then drain.
      await new Promise((resolve) => setTimeout(resolve));
      await flushInit(ranking.map(({ id }) => id));
      expect(start).toHaveBeenCalledTimes(1);
    });

    // #5502: a vote in the Autopilot tab's centre panel is the test's: it goes
    // to /api/line-test, never through the vote state, and the panel then
    // shows the next pick. Undo is off there; ↓ walks back instead.
    it("votes the test's pick in the ordinary centre panel, to the test, not the vote state", async () => {
      sortState.setSortResults(ranking, 0.5, lineBalance('unchecked'));
      fixture.componentInstance.onFindTabChange('autopilot');
      httpMock.expectOne('/api/line-test/start').flush(wireLineTest(wireTest({ picks: [1, 2] })));
      await settleWithPanel(fixture, httpMock);
      const view = fixture.componentInstance;
      const panel = view.centerPanel()!;
      expect(panel.media()?.id).toBe(1);
      const submit = vi.spyOn(view.voteState, 'submitToggleVoteAndRecord');
      const undo = vi.spyOn(view.voteState, 'undo');

      panel.castVote('good');
      // The swipe runs before the vote is handed over.
      await new Promise((resolve) => setTimeout(resolve, 250));
      const req = httpMock.expectOne('/api/line-test/votes');
      expect(req.request.body).toEqual({ votes: [{ id: 1, label: 'good' }] });
      req.flush(wireLineTest(wireTest({ picks: [2], labelled: 1, votes: wireVotes([1, 'good']) })));
      await settleWithPanel(fixture, httpMock);
      expect(submit).not.toHaveBeenCalled();
      expect(view.centerPanel()!.media()?.id).toBe(2);
      expect(view.centerPanel()!.isGood).toBe(false);

      // ↓ walks back to the pick just voted, lit with its vote.
      view.centerPanel()!.navigateRequested.emit('back');
      await settleWithPanel(fixture, httpMock);
      expect(view.centerPanel()!.media()?.id).toBe(1);
      expect(view.centerPanel()!.isGood).toBe(true);
      TestBed.inject(KeyboardService).action$.next({ type: 'undo' });
      expect(undo).not.toHaveBeenCalled();
    });

    // A view left within that tick used to start its last panel anyway: the
    // shortcuts listened on with no panel to stop them, and every later
    // spec in the worker met a stray ArrowRight handler that blurred focus.
    it('starts no centre panel once the view is gone', async () => {
      const start = vi.spyOn(TestBed.inject(KeyboardService), 'start');
      sortState.setSortResults(ranking, 0.5, lineBalance('unchecked'));
      fixture.componentInstance.onFindTabChange('autopilot');
      httpMock.expectOne('/api/line-test/start').flush(wireLineTest(wireTest({ picks: [1, 2] })));
      await settleZoneless(fixture);
      start.mockClear();

      fixture.componentInstance.onFindTabChange('review');
      TestBed.tick();
      fixture.destroy();
      await new Promise((resolve) => setTimeout(resolve));
      expect(start).not.toHaveBeenCalled();
    });
  });

  describe('Move to AutoFind (#5344)', () => {
    beforeEach(() => setUp(true));

    it("asks where a first AutoFind detector's results go once the move lands", async () => {
      const offer = vi.spyOn(TestBed.inject(AutoFindSetupService), 'offerAfterMove').mockResolvedValue();
      vi.spyOn(TestBed.inject(Router), 'navigate').mockResolvedValue(true);
      await flushInit([1]);
      fixture.componentInstance.onMoveToAutoFind();
      expect(offer).not.toHaveBeenCalled();
      httpMock.expectOne('/api/detectors/registry/det1/autofind').flush({ ok: true, autofind: true });
      expect(offer).toHaveBeenCalledWith({ id: 'det1', name: expect.any(String) });
    });
  });
});

describe('FindViewComponent folding the side panels (#4673)', () => {
  let fixture: ComponentFixture<FindViewComponent>;
  let httpMock: HttpTestingController;

  /** Drain the init loads, answering settings with *saved* (no hide keys: the hidden default). */
  async function flushInit(saved: Record<string, unknown> = {}): Promise<void> {
    TestBed.tick();
    for (let i = 0; i < 3; i++) {
      await settleResource();
      httpMock.match('/api/medias/ids').forEach((req) => req.flush([{ id: 1, media_type: 'image' }]));
      httpMock.match('/api/votes?scope=verified').forEach((req) =>
        req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
      );
      httpMock
        .match((req) => req.url === '/api/settings' && req.method === 'GET')
        .forEach((req) => req.flush({ volume: 0.8, ...saved }));
      httpMock.match('/api/balance').forEach((req) => req.flush({ beta: 1 }));
      httpMock.match('/api/media-types').forEach((req) => req.flush({ media_types: [] }));
      httpMock.match('/api/embedders').forEach((req) => req.flush([]));
      httpMock.match('/api/dataset/status').forEach((req) => req.flush({ display_name: 'ds' }));
    }
    await settleZoneless(fixture);
  }

  const el = () => fixture.nativeElement as HTMLElement;
  const layout = () => el().querySelector('.layout')!.classList;
  const settingsPuts = () =>
    httpMock.match((req) => req.url === '/api/settings' && req.method === 'PUT').map((req) => {
      req.flush({});
      return req.request.body;
    });

  beforeEach(async () => {
    await configureZoneless({
      imports: [FindViewComponent],
      providers: [...provideHttpTesting(), provideRouter([])],
    }).compileComponents();
    fixture = TestBed.createComponent(FindViewComponent);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    fixture.destroy();
    TestBed.inject(VoteStateService).stopPolling();
    httpMock.match(() => true).forEach((req) => {
      if (!req.cancelled) req.flush([]);
    });
  });

  it('opens on Autopilot with both sides folded to their strips by default', async () => {
    await flushInit();
    expect(layout()).toContain('layout--left-collapsed');
    expect(layout()).toContain('layout--right-collapsed');
    expect(el().querySelector('.left-tabs')).toBeNull();
    expect(el().querySelector('.panel-left .side-strip')!.textContent).toContain('Autopilot');
    expect(el().querySelector('vt-line-test-result')).toBeNull();
    expect(el().querySelector('.panel-right .side-strip')!.textContent).toContain('Result');
  });

  it('keeps the left open on Review, which is driven from its list, and the right folded', async () => {
    await flushInit();
    fixture.componentInstance.onFindTabChange('review');
    await flushInit();
    expect(layout()).not.toContain('layout--left-collapsed');
    expect(el().querySelector('vt-media-list')).not.toBeNull();
    expect(el().querySelector('vt-right-panel')).toBeNull();
    expect(el().querySelector('.panel-right .side-strip')!.textContent).toContain('Labels');
  });

  it('opens a side from its strip and remembers it', async () => {
    await flushInit();
    el().querySelector<HTMLButtonElement>('.panel-left .side-strip')!.click();
    await settleZoneless(fixture);
    expect(layout()).not.toContain('layout--left-collapsed');
    expect(el().querySelector('.left-tabs')).not.toBeNull();
    expect(settingsPuts()).toEqual([{ hide_left_panel: false }]);
  });

  it('opens the result on its own when the verdict lands, without touching the setting', async () => {
    await flushInit();
    const view = fixture.componentInstance;
    view.lineTest.response.set(wireLineTest(wireTest({ phase: 'done' })));
    await settleZoneless(fixture);
    expect(el().querySelector('vt-line-test-result')).not.toBeNull();
    expect(layout()).not.toContain('layout--right-collapsed');
    expect(settingsPuts()).toEqual([]);

    // Folded again, it stays folded for this verdict...
    el().querySelector<HTMLButtonElement>('.panel-right .side-bar button')!.click();
    await settleZoneless(fixture);
    expect(el().querySelector('vt-line-test-result')).toBeNull();
    expect(settingsPuts()).toEqual([{ hide_right_panel: true }]);
    view.onFindTabChange('review');
    view.onFindTabChange('autopilot');
    await settleZoneless(fixture);
    expect(el().querySelector('vt-line-test-result')).toBeNull();

    // ...and the next test's verdict opens it again.
    view.lineTest.response.set(wireLineTest(wireTest({ phase: 'matches' })));
    await settleZoneless(fixture);
    view.lineTest.response.set(wireLineTest(wireTest({ phase: 'done' })));
    await settleZoneless(fixture);
    expect(el().querySelector('vt-line-test-result')).not.toBeNull();
  });

  it('opens a folded side when its divider is dragged out past the panel minimum', async () => {
    await flushInit();
    const layoutEl = el().querySelector('.layout') as HTMLElement;
    vi.spyOn(layoutEl, 'getBoundingClientRect').mockReturnValue({ left: 0, right: 1200, width: 1200 } as DOMRect);
    const divider = el().querySelectorAll<HTMLElement>('.pane-divider')[1];

    divider.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    document.dispatchEvent(new MouseEvent('mousemove', { clientX: 1100 }));
    expect(fixture.componentInstance.rightCollapsed()).toBe(true);
    document.dispatchEvent(new MouseEvent('mousemove', { clientX: 900 }));
    expect(fixture.componentInstance.rightCollapsed()).toBe(false);
    document.dispatchEvent(new MouseEvent('mouseup'));
    expect(layoutEl.style.getPropertyValue('--right-width')).toBe('300px');
  });

  // #5795: Tune's panels are `PanelLayoutService`'s, as Train's are, so they
  // restore, save and snap the way Train's do.
  it('restores the width Train saved, and saves the one its divider is released at', async () => {
    await flushInit({ ...PANELS_OPEN, panel_pct_left: { image: 320, audio: 410 } });
    const layoutEl = el().querySelector('.layout') as HTMLElement;
    expect(layoutEl.style.getPropertyValue('--left-width')).toBe('320px');

    vi.spyOn(layoutEl, 'getBoundingClientRect').mockReturnValue({ left: 0, right: 1200, width: 1200 } as DOMRect);
    const divider = el().querySelectorAll<HTMLElement>('.pane-divider')[0];
    divider.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, clientX: 320 }));
    await settleZoneless(fixture);
    expect(divider.classList).toContain('dragging');
    document.dispatchEvent(new MouseEvent('mousemove', { clientX: 400 }));
    expect(layoutEl.style.getPropertyValue('--left-width')).toBe('400px');
    document.dispatchEvent(new MouseEvent('mouseup'));
    expect(settingsPuts()).toEqual([{ panel_pct_left: { image: 400, audio: 410 } }]);
    await settleZoneless(fixture);
    expect(divider.classList).not.toContain('dragging');
  });

  it('snaps both panels tight once its medias land', async () => {
    vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(0);
    const snap = vi.spyOn(
      fixture.componentInstance.panels as unknown as { snapWhenGridReady: (side: 'left' | 'right', attempt?: number) => void },
      'snapWhenGridReady',
    );
    await flushInit();
    const started = snap.mock.calls.filter(([, attempt]) => !attempt).map(([side]) => side);
    expect(started.sort()).toEqual(['left', 'right']);
  });
});
