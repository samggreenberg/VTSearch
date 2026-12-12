import { ComponentFixture, TestBed } from '@angular/core/testing';

import { HttpTestingController } from '@angular/common/http/testing';

import { RightPanelComponent } from './right-panel.component';
import { VoteStateService } from '../../services/vote-state.service';
import { CORRECTIONS_READ_ONLY_HINT } from '../../utils/detector-sharing';
import type { DetectorLabelView } from '../../generated/api-client/models/detector-label-view';
import { configureZoneless } from '../../testing/zoneless-testbed';
import { settleResource, settleZoneless } from '../../testing/settle-resource';
import { provideHttpTesting } from '../../testing/test-providers';

/**
 * Zoneless staleness canary for the right panel.
 * The panel used to mirror six `VoteStateService`
 * observables into plain fields via `subscribe`; Phase 2.5 signalized the service
 * and replaced those mirrors with `computed`s over its getters. This drives the
 * vote state through the production channel (`applyOptimisticState`, the same
 * signal write a vote click makes) and asserts the rendered DOM repaints with NO
 * manual `detectChanges()` — the Find-mode Browse action enables only when the
 * good set (verified goods plus the view's unverified count) is non-empty, so
 * a stale mirror would leave it disabled.
 */
describe('RightPanelComponent (zoneless votes canary)', () => {
  let fixture: ComponentFixture<RightPanelComponent>;
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await configureZoneless({
      imports: [RightPanelComponent],
      providers: [...provideHttpTesting()],
    }).compileComponents();

    fixture = TestBed.createComponent(RightPanelComponent);
    httpMock = TestBed.inject(HttpTestingController);
    // Find mode renders the good bucket with the Browse/To-Dataset/Export
    // actions whose disabled state reads the `goodIds()` / `verifiedIds()`
    // computeds and the unverified count input.
    fixture.componentRef.setInput('mode', 'find');
    fixture.componentRef.setInput('medias', [
      { id: 1, media_type: 'audio', filename: 'a.wav', md5: 'x', custom_metadata: {} },
    ]);
  });

  afterEach(() => {
    fixture.componentInstance.ngOnDestroy();
    TestBed.inject(VoteStateService).stopPolling();
    httpMock.match(() => true).forEach((req) => {
      if (!req.cancelled) req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} });
    });
    fixture.destroy();
  });

  function browseButton(): HTMLButtonElement | null {
    return fixture.nativeElement.querySelector('button[aria-label="Browse"]');
  }

  // Drain init: the settings rxResource loader and the first votes poll. Hold
  // nothing back; the state change under test is driven without HTTP below.
  async function flushInit(): Promise<void> {
    TestBed.tick();
    for (let i = 0; i < 3; i++) {
      await settleResource();
      httpMock.match('/api/settings').forEach((req) => req.flush({ volume: 1 }));
      httpMock.match('/api/votes').forEach((req) =>
        req.flush({ good: [], bad: [], click_times: {}, learned_scores: {} }),
      );
    }
  }

  it('enables the Find Browse action when a good vote lands, no manual detectChanges', async () => {
    await flushInit();
    await settleZoneless(fixture);

    // No goods yet → the Browse action is disabled.
    const btn = browseButton();
    expect(btn).not.toBeNull();
    expect(btn!.disabled).toBe(true);

    // Production channel: an optimistic good vote writes the goodVotes signal
    // (the same path a vote click takes) and the view marks the item verified
    // (`FindViewComponent.onMediaVoted`), with no HTTP.
    const voteState = TestBed.inject(VoteStateService);
    voteState.applyOptimisticState(1, 'good');
    voteState.setOptimisticVerified(1, true);
    await settleZoneless(fixture);

    // The computeds updated and the getter-bound `[disabled]` repainted with
    // no manual pump. A stale mirror would keep it disabled.
    expect(browseButton()!.disabled).toBe(false);
  });

  it('takes the unverified counts from the view, not the vote piles (#5115)', async () => {
    await flushInit();
    await settleZoneless(fixture);
    expect(browseButton()!.disabled).toBe(true);

    // Find reads only the verified votes, so the unverified goods come from the
    // view's count over the ranking: Browse acts on them with nothing verified.
    fixture.componentRef.setInput('unverifiedGoodCount', 1234);
    fixture.componentRef.setInput('unverifiedBadCount', 56);
    await settleZoneless(fixture);

    expect(browseButton()!.disabled).toBe(false);
    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('1,234 Unverified Good');
    expect(text).toContain('56 Unverified Bad');
  });
});

describe('RightPanelComponent', () => {
  let component: RightPanelComponent;
  let fixture: ComponentFixture<RightPanelComponent>;
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await configureZoneless({
      imports: [RightPanelComponent],
      providers: [...provideHttpTesting()],
    }).compileComponents();

    fixture = TestBed.createComponent(RightPanelComponent);
    component = fixture.componentInstance;
    httpMock = TestBed.inject(HttpTestingController);
  });

  function cleanup(): void {
    // Stops the labelset poller the hook owns. The labelset subscriptions ride
    // on the component's `DestroyRef` and outlive a bare hook call, so the
    // discard below is what clears them out of `httpMock`.
    component.ngOnDestroy();
    const voteState = TestBed.inject(VoteStateService);
    voteState.stopPolling();
    httpMock.match(() => true); // discard any pending requests
  }

  async function flushInit(): Promise<void> {
    TestBed.tick();
    // Let anything the hooks scheduled on a real macrotask issue its GET.
    await new Promise<void>((resolve) => setTimeout(resolve));
    // Settings request
    TestBed.tick(); // flush the SettingsStateService rxResource loader (root effect)
    httpMock.expectOne('/api/settings').flush({
      volume: 1,
    });
  }

  it('should create', async () => {
    await flushInit();
    expect(component).toBeTruthy();
    cleanup();
  });

  it('shows the vote state, and leaves its polling to the view', async () => {
    await flushInit();
    // The panel unmounts while it is folded (#4673): the poll is the view's.
    httpMock.expectNone('/api/votes');

    TestBed.inject(VoteStateService).loadVotes();
    httpMock.expectOne('/api/votes').flush({
      good: [1, 2],
      bad: [3],
      click_times: { '1': 1, '2': 2, '3': 3 },
      learned_scores: { '1': 0.9, '2': 0.8, '3': 0.1 },
    });

    expect(component.goodIds()).toEqual([1, 2]);
    expect(component.badIds()).toEqual([3]);
    expect(component.clickTimes()).toEqual({ '1': 1, '2': 2, '3': 3 });
    expect(component.learnedScores()).toEqual({ '1': 0.9, '2': 0.8, '3': 0.1 });
    cleanup();
  });

  it('should change sort mode', async () => {
    await flushInit();
    component.onSortModeChange('name-asc');
    expect(component.sortMode).toBe('name-asc');
    cleanup();
  });

  it('should emit mediaSelected', async () => {
    await flushInit();
    vi.spyOn(component.mediaSelected, 'emit');
    component.onMediaSelected(42);
    expect(component.mediaSelected.emit).toHaveBeenCalledWith(42);
    cleanup();
  });

  // #5769: a stored label outside the loaded dataset has no media id to
  // select, so the pick goes to the host as the label itself.
  it('hands a label not in the dataset to the host, and selects one that is', async () => {
    await flushInit();
    const selected: number[] = [];
    const stray: DetectorLabelView[] = [];
    component.mediaSelected.subscribe((id) => selected.push(id));
    component.strayLabelSelected.subscribe((elem) => stray.push(elem));
    const elem: DetectorLabelView = {
      id: 'e1', filename: 'a.jpg', name: 'a.jpg', origin_name: 'a.jpg', label: 'good',
      md5: 'm', media_type: 'image', score: -1, time: 1,
    };

    component.onLabelsetElementSelected({ ...elem, cid: null });
    component.onLabelsetElementSelected({ ...elem, cid: 7 });

    expect(stray.map((e) => e.id)).toEqual(['e1']);
    expect(selected).toEqual([7]);
    cleanup();
  });

  it('should rename detector via detectors-registry-api', async () => {
    fixture.componentRef.setInput('trainMode', { model: { name: 'Old', registry_id: 'r1' } });
    await flushInit();

    component.onDetectorRenamed('New Name');
    const req = httpMock.expectOne('/api/detectors/registry/r1/rename');
    expect(req.request.method).toBe('PUT');
    expect(req.request.body).toEqual({ name: 'New Name' });
    req.flush({});

    expect(component.trainMode()!.model.name).toBe('New Name');
    cleanup();
  });

  it('should not rename if no registry_id', async () => {
    fixture.componentRef.setInput('trainMode', { model: { name: 'Old' } });
    await flushInit();

    component.onDetectorRenamed('New');
    cleanup();
  });

  it('should not rename if no trainMode', async () => {
    fixture.componentRef.setInput('trainMode', null);
    await flushInit();

    component.onDetectorRenamed('New');
    cleanup();
  });

  it('should render detector context bar when trainMode set', async () => {
    fixture.componentRef.setInput('trainMode', { model: { name: 'Test Detector', registry_id: 'r1' } });
    await flushInit();
    TestBed.tick();

    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.train-context-bar')).toBeTruthy();
    cleanup();
  });

  it('should not render detector context bar when trainMode is null', async () => {
    fixture.componentRef.setInput('trainMode', null);
    await flushInit();
    TestBed.tick();

    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.train-context-bar')).toBeFalsy();
    cleanup();
  });

  it('should render both good and bad label lists', async () => {
    await flushInit();
    TestBed.tick();

    const el = fixture.nativeElement as HTMLElement;
    const labelLists = el.querySelectorAll('vt-label-list');
    expect(labelLists.length).toBe(2);
    cleanup();
  });

  it('should render label sort dropdown', async () => {
    await flushInit();
    TestBed.tick();

    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('vt-label-sort')).toBeTruthy();
    cleanup();
  });

  it("turns Add Corrections off for a received detector, saying why (#5721)", async () => {
    fixture.componentRef.setInput('mode', 'find');
    await flushInit();
    TestBed.tick();
    const button = () => (fixture.nativeElement as HTMLElement).querySelector('.corrections-btn') as HTMLButtonElement;
    expect(button().disabled).toBe(false);

    fixture.componentRef.setInput('readOnly', true);
    TestBed.tick();
    expect(button().disabled).toBe(true);
    expect(button().title).toBe(CORRECTIONS_READ_ONLY_HINT);
    const emitted = vi.fn();
    component.addCorrections.subscribe(emitted);
    component.onAddCorrections();
    expect(emitted).not.toHaveBeenCalled();
    cleanup();
  });
});
