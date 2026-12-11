import { ComponentFixture, TestBed } from '@angular/core/testing';
import { computed, signal } from '@angular/core';

import { HttpTestingController } from '@angular/common/http/testing';
import { LeftPanelComponent } from './left-panel.component';
import { PhotoGridComponent } from './photo-grid/photo-grid.component';
import { CollapsePhotosService } from '../../services/collapse-photos.service';
import type { Media } from '../../models/api.models';
import { settleResource } from '../../testing/settle-resource';
import { provideZoneless } from '../../testing/zoneless-testbed';
import { provideHttpTesting } from '../../testing/test-providers';
import { BALANCE_STATES, lineBalance } from '../../testing/line-balance';

describe('LeftPanelComponent', () => {
  let component: LeftPanelComponent;
  let fixture: ComponentFixture<LeftPanelComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [LeftPanelComponent],
      providers: [...provideZoneless(), ...provideHttpTesting()],
    }).compileComponents();

    fixture = TestBed.createComponent(LeftPanelComponent);
    component = fixture.componentInstance;
    TestBed.tick();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });

  it('should default to autopilot tab', () => {
    expect(component.activeTab()).toBe('autopilot');
  });

  it('should emit autopilotStart on init', () => {
    const fresh = TestBed.createComponent(LeftPanelComponent);
    const comp = fresh.componentInstance;
    vi.spyOn(comp.autopilotStart, 'emit');
    TestBed.tick();
    expect(comp.autopilotStart.emit).toHaveBeenCalled();
  });

  it("has Toasty explain the Review tab when the host asks (#4807)", () => {
    fixture.componentRef.setInput('panelMode', 'find');
    fixture.componentRef.setInput('findTab', 'review');
    fixture.componentRef.setInput('reviewHint', true);
    TestBed.tick();
    const hint = fixture.nativeElement.querySelector('vt-toasty-hint');
    expect(hint?.textContent).toContain('Every item is here, best match first');
    fixture.componentRef.setInput('reviewHint', false);
    TestBed.tick();
    expect(fixture.nativeElement.querySelector('vt-toasty-hint')).toBeNull();
  });

  it('should switch to manual tab', () => {
    component.setTab('manual');
    expect(component.activeTab()).toBe('manual');
  });

  it('should default to manual tab when autopilotEnabled is false', () => {
    const fresh = TestBed.createComponent(LeftPanelComponent);
    const comp = fresh.componentInstance;
    fresh.componentRef.setInput('autopilotEnabled', false);
    vi.spyOn(comp.autopilotStart, 'emit');
    TestBed.tick();
    expect(comp.activeTab()).toBe('manual');
    expect(comp.autopilotStart.emit).not.toHaveBeenCalled();
  });

  it('should default to manual and not start autopilot when autopilotDisabled', () => {
    const fresh = TestBed.createComponent(LeftPanelComponent);
    const comp = fresh.componentInstance;
    fresh.componentRef.setInput('autopilotDisabled', true);
    vi.spyOn(comp.autopilotStart, 'emit');
    TestBed.tick();
    expect(comp.activeTab()).toBe('manual');
    expect(comp.autopilotStart.emit).not.toHaveBeenCalled();
  });

  it('should fall back to manual when autopilot becomes disabled after starting', () => {
    // Default init lands on the autopilot tab.
    expect(component.activeTab()).toBe('autopilot');
    vi.spyOn(component.autopilotStop, 'emit');
    fixture.componentRef.setInput('autopilotDisabled', true);
    TestBed.tick();
    expect(component.activeTab()).toBe('manual');
    expect(component.autopilotStop.emit).toHaveBeenCalled();
  });

  it('should ignore clicks on the autopilot tab while it is disabled', () => {
    component.setTab('manual');
    fixture.componentRef.setInput('autopilotDisabled', true);
    TestBed.tick();
    vi.spyOn(component.autopilotStart, 'emit');
    component.setTab('autopilot');
    expect(component.activeTab()).toBe('manual');
    expect(component.autopilotStart.emit).not.toHaveBeenCalled();
  });

  it('should disable the autopilot tab button when autopilotDisabled', () => {
    fixture.componentRef.setInput('autopilotDisabled', true);
    TestBed.tick();
    const el = fixture.nativeElement as HTMLElement;
    const tabs = el.querySelectorAll<HTMLButtonElement>('.left-tab');
    // Second tab is Autopilot.
    expect(tabs[1].disabled).toBe(true);
  });

  it('should render autopilot tab content by default', () => {
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.tab-panel-autopilot')).toBeTruthy();
    expect(el.querySelector('.tab-panel-manual')).toBeNull();
  });

  it('should render manual tab content when switched', () => {
    const el = fixture.nativeElement as HTMLElement;
    (el.querySelectorAll<HTMLButtonElement>('.left-tab')[0]).click(); // Manual
    TestBed.tick();
    expect(el.querySelector('.tab-panel-manual')).toBeTruthy();
    expect(el.querySelector('.tab-panel-autopilot')).toBeNull();
  });

  it('should show active class on selected tab', () => {
    const el = fixture.nativeElement as HTMLElement;
    const tabs = el.querySelectorAll<HTMLButtonElement>('.left-tab');
    // Default: autopilot is active (second tab)
    expect(tabs[0].classList.contains('active')).toBe(false);
    expect(tabs[1].classList.contains('active')).toBe(true);

    tabs[0].click(); // Manual
    TestBed.tick();
    const tabsAfter = el.querySelectorAll('.left-tab');
    expect(tabsAfter[0].classList.contains('active')).toBe(true);
    expect(tabsAfter[1].classList.contains('active')).toBe(false);
  });

  it('should emit autopilotStart when switching to autopilot tab', () => {
    component.setTab('manual');
    vi.spyOn(component.autopilotStart, 'emit');
    component.setTab('autopilot');
    expect(component.autopilotStart.emit).toHaveBeenCalled();
  });

  it('should emit autopilotStop when switching from autopilot to manual tab', () => {
    vi.spyOn(component.autopilotStop, 'emit');
    component.setTab('manual');
    expect(component.autopilotStop.emit).toHaveBeenCalled();
  });

  it('should not emit start when setting the same tab', () => {
    vi.spyOn(component.autopilotStart, 'emit');
    component.setTab('autopilot');
    expect(component.autopilotStart.emit).not.toHaveBeenCalled();
  });

  it('should emit autopilotRefocus when clicking already-active autopilot tab', () => {
    vi.spyOn(component.autopilotRefocus, 'emit');
    component.setTab('autopilot');
    expect(component.autopilotRefocus.emit).toHaveBeenCalled();
  });

  it('should not emit autopilotRefocus when clicking already-active manual tab', () => {
    component.setTab('manual');
    vi.spyOn(component.autopilotRefocus, 'emit');
    component.setTab('manual');
    expect(component.autopilotRefocus.emit).not.toHaveBeenCalled();
  });

  it('should emit sortModeChange', () => {
    vi.spyOn(component.sortModeChange, 'emit');
    component.sortModeChange.emit('learned');
    expect(component.sortModeChange.emit).toHaveBeenCalledWith('learned');
  });

  it('should emit mediaSelect', () => {
    vi.spyOn(component.mediaSelect, 'emit');
    component.mediaSelect.emit(42);
    expect(component.mediaSelect.emit).toHaveBeenCalledWith(42);
  });

  describe('under the Autopilot-only lock (#4666)', () => {
    function locked(inputs: Record<string, unknown> = {}): ComponentFixture<LeftPanelComponent> {
      const fresh = TestBed.createComponent(LeftPanelComponent);
      fresh.componentRef.setInput('autopilotOnly', true);
      for (const [name, value] of Object.entries(inputs)) fresh.componentRef.setInput(name, value);
      return fresh;
    }

    it('renders no tab bar in Train, only the Autopilot panel', () => {
      const fresh = locked();
      TestBed.tick();
      const el = fresh.nativeElement as HTMLElement;
      expect(el.querySelector('.left-tabs')).toBeNull();
      expect(el.querySelector('.tab-panel-autopilot')).toBeTruthy();
      expect(el.querySelector('.tab-panel-manual')).toBeNull();
    });

    it('renders no tab bar in Tune', () => {
      const fresh = locked({ panelMode: 'find' });
      TestBed.tick();
      expect((fresh.nativeElement as HTMLElement).querySelector('.left-tabs')).toBeNull();
    });

    it('starts Autopilot even when the user last left it for Manual', () => {
      const fresh = locked({ autopilotEnabled: false });
      vi.spyOn(fresh.componentInstance.autopilotStart, 'emit');
      TestBed.tick();
      expect(fresh.componentInstance.activeTab()).toBe('autopilot');
      expect(fresh.componentInstance.autopilotStart.emit).toHaveBeenCalled();
    });

    it('refuses a switch to Manual', () => {
      const fresh = locked();
      TestBed.tick();
      fresh.componentInstance.setTab('manual');
      expect(fresh.componentInstance.activeTab()).toBe('autopilot');
    });

    it('says why when Autopilot has nothing to start from, instead of falling back to Manual', () => {
      const fresh = locked({ autopilotDisabled: true });
      vi.spyOn(fresh.componentInstance.autopilotStart, 'emit');
      TestBed.tick();
      const el = fresh.nativeElement as HTMLElement;
      expect(fresh.componentInstance.activeTab()).toBe('autopilot');
      expect(fresh.componentInstance.autopilotStart.emit).not.toHaveBeenCalled();
      expect(el.querySelector('.autopilot-blocked-note')).toBeTruthy();
      expect(el.querySelector('vt-autopilot-panel')).toBeNull();
    });

    it('stops in place when Autopilot becomes impossible, and starts again once it is not', () => {
      const fresh = locked();
      const comp = fresh.componentInstance;
      TestBed.tick();
      vi.spyOn(comp.autopilotStop, 'emit');
      vi.spyOn(comp.autopilotStart, 'emit');

      fresh.componentRef.setInput('autopilotDisabled', true);
      TestBed.tick();
      expect(comp.activeTab()).toBe('autopilot');
      expect(comp.autopilotStop.emit).toHaveBeenCalled();

      fresh.componentRef.setInput('autopilotDisabled', false);
      TestBed.tick();
      expect(comp.autopilotStart.emit).toHaveBeenCalled();
    });

    it('moves a panel already on Manual to Autopilot when the lock lands late', () => {
      component.setTab('manual');
      vi.spyOn(component.autopilotStart, 'emit');
      fixture.componentRef.setInput('autopilotOnly', true);
      TestBed.tick();
      expect(component.activeTab()).toBe('autopilot');
      expect(component.autopilotStart.emit).toHaveBeenCalled();
    });
  });

  /**
   * The grid lists every item, labeled or not, each with its own vote badge —
   * so the count in the header says nothing about whether any of them are
   * still worth clicking. The note is what distinguishes "there is nothing
   * left to pick" from "what I want is further down" (#4028).
   */
  describe('the "All labeled" note (#4028)', () => {
    const stub = (id: number): Media => ({ id, media_type: 'image' }) as Media;
    const note = () =>
      (fixture.nativeElement as HTMLElement).querySelector('.all-labeled-note');

    function show(inputs: Record<string, unknown>): void {
      component.setTab('manual');
      for (const [k, v] of Object.entries(inputs)) fixture.componentRef.setInput(k, v);
      TestBed.tick();
    }

    it('stays away while an item is unlabeled', () => {
      show({
        medias: [stub(1), stub(2)],
        goodVotes: new Set([1]),
        badVotes: new Set<number>(),
      });
      expect(component.allLabeled()).toBe(false);
      expect(note()).toBeNull();
    });

    it('appears once every item in the grid carries a label', () => {
      show({
        medias: [stub(1), stub(2)],
        goodVotes: new Set([1]),
        badVotes: new Set([2]),
      });
      expect(component.allLabeled()).toBe(true);
      expect(note()!.textContent).toContain('All labeled');
    });

    it('stays away in Find mode, where the queue is measured by verified', () => {
      show({
        panelMode: 'find',
        medias: [stub(1)],
        goodVotes: new Set([1]),
        badVotes: new Set<number>(),
      });
      expect(component.allLabeled()).toBe(false);
    });

    it('stays away on an empty grid — nothing loaded is not nothing left', () => {
      show({ medias: [], goodVotes: new Set<number>(), badVotes: new Set<number>() });
      expect(component.allLabeled()).toBe(false);
    });
  });

  /**
   * Before any sort runs, Manual's ranking is empty while the dataset is not.
   * The grid must say how to get items on screen, not "Nothing to show",
   * which reads as an empty dataset (#4157).
   */
  describe('Manual grid before a sort (#4157)', () => {
    const stub = (id: number): Media => ({ id, media_type: 'image' }) as Media;
    const empty = () =>
      (fixture.nativeElement as HTMLElement).querySelector('.empty-list');

    function show(inputs: Record<string, unknown>): void {
      component.setTab('manual');
      for (const [k, v] of Object.entries(inputs)) fixture.componentRef.setInput(k, v);
      TestBed.tick();
    }

    it('asks for a sort order instead of claiming there is nothing', () => {
      show({ medias: [stub(1), stub(2)], sortOrder: [] });
      expect(empty()!.textContent).toContain('Choose a sort order above');
      expect(empty()!.textContent).not.toContain('Nothing to show');
    });

    it('says it is sorting while a sort is in flight', () => {
      show({ medias: [stub(1)], sortOrder: [], sortBusy: true });
      expect(empty()!.textContent).toContain('Sorting');
    });

    it('still reports an empty dataset as such', () => {
      show({ medias: [], sortOrder: [] });
      expect(empty()!.textContent).toContain('No media loaded');
    });
  });

  describe("the Train header's counts (#5772)", () => {
    const stub = (id: number): Media => ({ id, media_type: 'image' }) as Media;

    /** Each cell of the counts under the name, in order; `null` when they are not rendered. */
    function counts(): string[] | null {
      const el = fixture.nativeElement.querySelector('.dataset-header vt-dataset-counts') as HTMLElement | null;
      if (!el) return null;
      return Array.from(el.querySelectorAll('dt, .count-row--dataset dd, .labelset-total, .labelset-here'))
        .map((cell) => cell.textContent!.trim());
    }

    beforeEach(() => {
      fixture.componentRef.setInput('datasetName', 'drawings');
      fixture.componentRef.setInput('medias', [stub(1), stub(2), stub(3)]);
      fixture.componentRef.setInput('goodVotes', new Set([1]));
      fixture.componentRef.setInput('badVotes', new Set([2]));
      fixture.componentRef.setInput('labelsetGoodCount', 7);
      fixture.componentRef.setInput('labelsetBadCount', 5);
    });

    it('shows the dataset size, the labelset and the labels from this dataset under its name', () => {
      fixture.componentRef.setInput('votesLoaded', true);
      TestBed.tick();
      expect(fixture.nativeElement.querySelector('.dataset-header .dataset-name').textContent).toContain('drawings');
      expect(counts()).toEqual(['Dataset', '3 images', 'Labelset', '12 labels', '2 from this dataset']);
    });

    it('shows on the Manual tab as well as Autopilot', () => {
      fixture.componentRef.setInput('votesLoaded', true);
      component.setTab('manual');
      TestBed.tick();
      expect(counts()).toContain('2 from this dataset');
    });

    it('waits for /api/votes before counting the labelset', () => {
      TestBed.tick();
      expect(component.labelsetCount()).toBeNull();
      expect(counts()).toEqual(['Dataset', '3 images']);
    });

    it('folds away with the panel, which keeps its own count on the strip', () => {
      fixture.componentRef.setInput('votesLoaded', true);
      fixture.componentRef.setInput('collapsed', true);
      TestBed.tick();
      expect(fixture.nativeElement.querySelector('.dataset-header')).toBeNull();
    });

    it("is not Tune's: there the vote sets hold the detector's calls", () => {
      fixture.componentRef.setInput('votesLoaded', true);
      fixture.componentRef.setInput('panelMode', 'find');
      TestBed.tick();
      expect(fixture.nativeElement.querySelector('.dataset-header .dataset-name').textContent).toContain('drawings');
      expect(counts()).toBeNull();
    });
  });

  describe('grid header (mediaTypeName)', () => {
    const stub = (media_type: string): Media => ({ id: 1, media_type }) as Media;

    function setMedias(medias: Media[]): void {
      fixture.componentRef.setInput('medias', medias);
    }

    it('derives the type label from the first grid item', () => {
      setMedias([stub('audio')]);
      expect(component.mediaTypeName()).toBe('Audio');
    });

    it('resets to "Media" when the grid empties (no stale type label)', () => {
      setMedias([stub('audio')]);
      expect(component.mediaTypeName()).toBe('Audio');
      // Switching to an empty grid must clear the previous type, not keep it.
      setMedias([]);
      expect(component.mediaTypeName()).toBe('Media');
    });

    it('re-derives when the grid switches media type', () => {
      setMedias([stub('audio')]);
      expect(component.mediaTypeName()).toBe('Audio');
      setMedias([stub('image')]);
      expect(component.mediaTypeName()).toBe('Image');
    });

    it('upgrades from the fallback to the display name when type metadata loads after the grid', async () => {
      const httpMock = TestBed.inject(HttpTestingController);
      // The media-types read rides `rxResource`, whose loader runs in a root
      // effect rather than during `detectChanges()`; tick so the GET is issued.
      TestBed.tick();
      // The grid populates before the getMediaTypes() request resolves, so the
      // header first shows the capitalized fallback.
      setMedias([stub('audio')]);
      expect(component.mediaTypeName()).toBe('Audio');

      // Metadata arrives late with a custom display name: the header must
      // upgrade instead of staying stuck on the fallback. The resource value
      // commits on a microtask, so settle before asserting. Two GETs match
      // here — the header's own rxResource read and the shared
      // MediaTypeCapabilityService.ensureLoaded() fired in ngOnInit — so flush
      // them all with the same payload.
      const reqs = httpMock.match((r) => r.url.includes('/api/media-types'));
      reqs.forEach((r) => r.flush({ media_types: [{ type_id: 'audio', name: 'Sound Clips' }] }));
      await settleResource();
      expect(component.mediaTypeName()).toBe('Sound Clips');
    });

    // #5661: the resource's `value()` throws once the read fails, and the
    // header read it straight through, so a failed media-types read threw at
    // every header binding instead of keeping the fallback.
    it('keeps the capitalized fallback when the type metadata fails to load', async () => {
      const httpMock = TestBed.inject(HttpTestingController);
      TestBed.tick();
      setMedias([stub('audio')]);
      const reqs = httpMock.match((r) => r.url.includes('/api/media-types'));
      expect(reqs.length).toBeGreaterThan(0);
      reqs.forEach((r) =>
        r.flush({ message: 'boom' }, { status: 500, statusText: 'Internal Server Error' }),
      );
      await settleResource();
      expect(component.mediaTypeName()).toBe('Audio');
    });
  });

  /**
   * The line always keeps a set, checked or not (#4272): the Find work-queue
   * actions (Browse / To Dataset / Export) gate on the positives above it in
   * every state, and the line draws the same in each (#4273). A null cut used
   * to disable them silently (#4247).
   */
  describe('in every balance state (#4272, #4413)', () => {
    const stub = (id: number): Media => ({ id, media_type: 'image' }) as Media;
    const ranking = [
      { id: 1, score: 0.9 },
      { id: 2, score: 0.6 },
      { id: 3, score: 0.4 },
    ];

    function show(panelMode: 'label' | 'find', balance: ReturnType<typeof lineBalance>): HTMLElement {
      fixture.componentRef.setInput('panelMode', panelMode);
      // Today's Find lives on the Review tab (#4524); Autopilot shows no list.
      fixture.componentRef.setInput('findTab', 'review');
      fixture.componentRef.setInput('medias', ranking.map(({ id }) => stub(id)));
      fixture.componentRef.setInput('sortOrder', ranking);
      fixture.componentRef.setInput('threshold', 0.5);
      fixture.componentRef.setInput('balance', balance);
      if (panelMode === 'label') component.setTab('manual');
      TestBed.tick();
      return fixture.nativeElement as HTMLElement;
    }

    it.each(BALANCE_STATES)('counts the unverified positives above the line when %s', (status) => {
      show('find', lineBalance(status));
      expect(component.unverifiedGoodCount).toBe(2);
    });

    it.each(BALANCE_STATES)('draws the plain line in Find and Label when %s', (status) => {
      for (const mode of ['find', 'label'] as const) {
        const line = show(mode, lineBalance(status)).querySelector('.media-threshold-line')!;
        expect(line.className).toBe('media-threshold-line');
        expect(line.textContent!.trim().toLowerCase()).toBe('threshold');
      }
    });

    it.each(BALANCE_STATES)('offers no check of its own in Train or Find when %s: only Autopilot runs one', (status) => {
      for (const mode of ['find', 'label'] as const) {
        expect(show(mode, lineBalance(status)).querySelector('.balance-check-btn, .balance-state button')).toBeNull();
      }
    });
  });

  /**
   * The Find row (#4246, #4413): the balance beside the unverified-positives
   * work-queue actions. The actions scope over the unverified items above the
   * line, so they gate on `unverifiedGoodCount`, which counts exactly those.
   */
  describe('the Find row', () => {
    const stub = (id: number): Media => ({ id, media_type: 'image' }) as Media;
    const actions = ['Browse unverified positives', 'Unverified positives to dataset', 'Export unverified positives'];

    function find(sortOrder: { id: number; score: number }[] | null, threshold: number | null): HTMLElement {
      fixture.componentRef.setInput('panelMode', 'find');
      fixture.componentRef.setInput('findTab', 'review');
      fixture.componentRef.setInput('medias', (sortOrder ?? []).map(({ id }) => stub(id)));
      fixture.componentRef.setInput('sortOrder', sortOrder);
      fixture.componentRef.setInput('threshold', threshold);
      TestBed.tick();
      return fixture.nativeElement as HTMLElement;
    }

    const button = (el: HTMLElement, label: string) =>
      el.querySelector(`.find-balance-row button[aria-label="${label}"]`) as HTMLButtonElement;

    describe('unverifiedGoodCount', () => {
      it('counts the items at or above the line', () => {
        find([{ id: 1, score: 0.9 }, { id: 2, score: 0.5 }, { id: 3, score: 0.49 }], 0.5);
        expect(component.unverifiedGoodCount).toBe(2);
      });

      it('is zero with no ranking or no line', () => {
        find(null, 0.5);
        expect(component.unverifiedGoodCount).toBe(0);
        find([{ id: 1, score: 0.9 }], null);
        expect(component.unverifiedGoodCount).toBe(0);
      });

      it('is zero when nothing clears the line', () => {
        find([{ id: 1, score: 0.2 }], 0.5);
        expect(component.unverifiedGoodCount).toBe(0);
      });
    });

    it('mounts the balance control, not the Inclusion stepper', () => {
      const el = find([{ id: 1, score: 0.9 }], 0.5);
      expect(el.querySelector('.find-balance-row vt-balance')).not.toBeNull();
      expect(el.querySelector('#inclusion-input')).toBeNull();
    });

    it('enables the work-queue actions only while an unverified positive exists', () => {
      let el = find([{ id: 1, score: 0.2 }], 0.5);
      actions.forEach((label) => expect(button(el, label).disabled).toBe(true));
      actions.forEach((label) => expect(button(el, label).title).toBe('No unreviewed likely matches left'));
      el = find([{ id: 1, score: 0.9 }], 0.5);
      actions.forEach((label) => expect(button(el, label).disabled).toBe(false));
    });

    it('disables the work-queue actions while Find is waiting', () => {
      fixture.componentRef.setInput('disabled', true);
      const el = find([{ id: 1, score: 0.9 }], 0.5);
      actions.forEach((label) => expect(button(el, label).disabled).toBe(true));
      actions.forEach((label) => expect(button(el, label).title).toBe('Wait for the current run to finish'));
    });

    it('emits each work-queue action', () => {
      const el = find([{ id: 1, score: 0.9 }], 0.5);
      const browse = vi.spyOn(component.browse, 'emit');
      const toDataset = vi.spyOn(component.toDataset, 'emit');
      const exported = vi.spyOn(component.unverifiedExport, 'emit');
      actions.forEach((label) => button(el, label).click());
      expect(browse).toHaveBeenCalledOnce();
      expect(toDataset).toHaveBeenCalledOnce();
      expect(exported).toHaveBeenCalledOnce();
    });

    it('shows the balance, its state and the count the line returns', () => {
      fixture.componentRef.setInput('beta', 0.25);
      fixture.componentRef.setInput('balance', lineBalance('checked', { beta: 0.25 }));
      fixture.componentRef.setInput('returned', 212);
      const el = find([{ id: 1, score: 0.9 }], 0.5);
      const checked = el.querySelector('.find-balance-row input[type="radio"]:checked') as HTMLInputElement;
      expect(checked.value).toBe('0.25');
      expect(el.querySelector('.find-balance-row .balance-state')!.textContent).toContain(
        "Checked the 32 kept you hadn't voted on · likely 78 ± 23% right, about half of them found (checked 5) · 32 more kept",
      );
    });

    it('forwards a picked balance as betaChange', () => {
      const el = find([{ id: 1, score: 0.9 }], 0.5);
      const emitted = vi.spyOn(component.betaChange, 'emit');
      (el.querySelector('.find-balance-row input[type="radio"][value="0.25"]') as HTMLInputElement).click();
      expect(emitted).toHaveBeenCalledWith(0.25);
    });
  });

  it('mounts the balance control in the Manual tab', () => {
    component.setTab('manual');
    TestBed.tick();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.tab-panel-manual vt-balance')).not.toBeNull();
  });
});

/**
 * Collapse to photos (#4751): the Faces | Photos switch in the ranking's
 * header, offered only where faces have photos, swaps the face list for the
 * photo grid in Train's Manual tab and Tune's Review tab.
 */
describe('LeftPanelComponent with Collapse to photos', () => {
  let fixture: ComponentFixture<LeftPanelComponent>;
  const offered = signal(false);
  const on = signal(false);
  const stub = {
    offered,
    on,
    active: computed(() => on() && offered()),
    set: (v: boolean) => on.set(v),
    toggle: () => on.update((v) => !v),
  };

  beforeEach(async () => {
    offered.set(false);
    on.set(false);
    await TestBed.configureTestingModule({
      imports: [LeftPanelComponent],
      providers: [...provideZoneless(), ...provideHttpTesting(), { provide: CollapsePhotosService, useValue: stub }],
    }).compileComponents();
    fixture = TestBed.createComponent(LeftPanelComponent);
    fixture.componentRef.setInput('autopilotEnabled', false);
    TestBed.tick();
  });

  function q(selector: string): HTMLElement | null {
    return (fixture.nativeElement as HTMLElement).querySelector(selector);
  }

  it('offers no switch, and keeps the face list, on a dataset whose faces have no photos', () => {
    on.set(true);
    TestBed.tick();
    expect(q('vt-collapse-photos-toggle .segmented-toggle')).toBeNull();
    expect(q('vt-media-list')).not.toBeNull();
    expect(q('vt-photo-grid')).toBeNull();
  });

  it('swaps the face list and its minimap for the photo grid in Manual', async () => {
    offered.set(true);
    TestBed.tick();
    expect(q('vt-collapse-photos-toggle .segmented-toggle')).not.toBeNull();
    expect(q('vt-media-list')).not.toBeNull();

    (q('vt-collapse-photos-toggle button[aria-label="Collapse to photos"]') as HTMLButtonElement).click();
    TestBed.tick();
    expect(on()).toBe(true);
    expect(q('vt-photo-grid')).not.toBeNull();
    expect(q('vt-media-list')).toBeNull();
    expect(q('vt-stripe-overview')).toBeNull();
  });

  it('hands Tune its hidden (verified) faces, and says the actions still send faces', async () => {
    offered.set(true);
    on.set(true);
    fixture.componentRef.setInput('panelMode', 'find');
    fixture.componentRef.setInput('findTab', 'review');
    fixture.componentRef.setInput('hiddenIds', new Set([7]));
    // One unverified positive above the line, so the actions are enabled and
    // their tooltips describe what they send (a disabled one says why, #5533).
    fixture.componentRef.setInput('sortOrder', [{ id: 1, score: 0.9 }]);
    fixture.componentRef.setInput('threshold', 0.5);
    TestBed.tick();
    const grid = fixture.debugElement.query((d) => d.componentInstance instanceof PhotoGridComponent)
      .componentInstance as PhotoGridComponent;
    expect(grid.hiddenIds()).toEqual(new Set([7]));
    const browse = q('button[aria-label="Browse unverified positives"]') as HTMLButtonElement;
    expect(browse.title).toContain('the faces themselves, not their photos');

    on.set(false);
    TestBed.tick();
    expect(browse.title).not.toContain('faces themselves');
  });
});
