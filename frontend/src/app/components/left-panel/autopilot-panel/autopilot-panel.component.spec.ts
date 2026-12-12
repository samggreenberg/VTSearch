import { signal, type WritableSignal } from '@angular/core';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideRouter, Router } from '@angular/router';
import { AutopilotPanelComponent } from './autopilot-panel.component';
import { BehaviorSubject } from 'rxjs';
import {
  AutopilotStateService,
  STOP_CAP_VOTES,
  TYPICAL_DONE_VOTES,
  type AutopilotState,
} from '../../../services/autopilot-state.service';
import type { AppSettings } from '../../../generated/api-client/models/app-settings';
import { SettingsStateService } from '../../../services/settings-state.service';
import { provideZoneless } from '../../../testing/zoneless-testbed';
import { settleZoneless } from '../../../testing/settle-resource';

/** Green-across-the-board status payload: drives the phase machine to the Spot Check step, then 'done'. */
const ALL_GREEN = {
  good_count: 0,
  bad_count: 0,
  total_count: 0,
  smart: { status: 'green' },
  stable: { status: 'green' },
  span: { status: 'green' },
};

/**
 * Span still short of green: a run's reading on the way to Done. A run whose
 * *first* reading is all green opened on a finished detector and runs no
 * check before Done, so a run that should meet the check reads this first.
 */
const SPAN_SHORT = { ...ALL_GREEN, span: { status: 'yellow' } };

/**
 * Good vote ids 1..n: 20 of them carry a run past every opening target, a
 * configured #4282 walk's included.
 */
function goods(n: number): Set<number> {
  return new Set(Array.from({ length: n }, (_, i) => i + 1));
}

/** Bad vote ids, numbered clear of {@link goods}. */
function bads(n: number): Set<number> {
  return new Set(Array.from({ length: n }, (_, i) => i + 101));
}

/** #4282's walk (20 Goods), off on photos since #4740 but still a configurable rule. */
function withWalk(svc: AutopilotStateService, moreToStart = 20): void {
  const s = svc as unknown as { stateSubject: BehaviorSubject<AutopilotState> };
  s.stateSubject.next({ ...s.stateSubject.value, moreToStart });
}

describe('AutopilotPanelComponent', () => {
  let component: AutopilotPanelComponent;
  let fixture: ComponentFixture<AutopilotPanelComponent>;
  let autopilotState: AutopilotStateService;
  // The panel reads only the Diversity goal from the settings. These specs run
  // with the step on (40); a goal of 0, the default since #5473, leaves it out.
  let settings: WritableSignal<Partial<AppSettings> | null>;

  beforeEach(async () => {
    settings = signal<Partial<AppSettings> | null>({ autopilot_goal_diversity: 40 });
    await TestBed.configureTestingModule({
      imports: [AutopilotPanelComponent],
      providers: [
        ...provideZoneless(),
        provideRouter([]),
        { provide: SettingsStateService, useValue: { settingsSignal: settings } },
      ],
    }).compileComponents();

    fixture = TestBed.createComponent(AutopilotPanelComponent);
    component = fixture.componentInstance;
    autopilotState = TestBed.inject(AutopilotStateService);
    await settleZoneless(fixture);
  });

  afterEach(() => {
    autopilotState.clear();
  });

  /**
   * Drive the phase machine to 'done' (every indicator green, votes past the
   * initial targets) — the state that offers the completion hand-off.
   */
  function reachDone(): void {
    // votesLoaded with a 0/0 labelset is "brand-new detector, votes have
    // arrived" — the run that actually did the training.
    fixture.componentRef.setInput('votesLoaded', true);
    fixture.componentRef.setInput('goodVotes', goods(20));
    fixture.componentRef.setInput('badVotes', bads(5));
    fixture.componentRef.setInput('labelingStatus', SPAN_SHORT);
    TestBed.tick();
    fixture.componentRef.setInput('labelingStatus', ALL_GREEN);
    TestBed.tick();
    closeDoneCheck();
  }

  /** Every light green reaches the Spot Check step; the view runs the check before Done, and Done follows. */
  function closeDoneCheck(): void {
    expect(autopilotState.state.phase).toBe('spot');
    autopilotState.beginSpotCheck('done');
    autopilotState.endSpotCheck();
    expect(autopilotState.state.phase).toBe('done');
  }

  it('should create', () => {
    expect(component).toBeTruthy();
  });

  it('should auto-start on init in good phase', () => {
    expect(component.state.phase).toBe('good');
    expect(component.running).toBe(true);
  });

  it('should emit started on init', async () => {
    autopilotState.clear();
    const fresh = TestBed.createComponent(AutopilotPanelComponent);
    const comp = fresh.componentInstance;
    vi.spyOn(comp.started, 'emit');
    await settleZoneless(fresh);
    expect(comp.started.emit).toHaveBeenCalled();
  });

  it('should show steps immediately', () => {
    const steps = fixture.nativeElement.querySelectorAll('.ap-step');
    expect(steps.length).toBe(6);
  });

  it('lists no More step on a photo dataset by default (#4740)', () => {
    expect(component.steps.map((st) => st.phase)).toEqual(['good', 'bad', 'hard', 'new', 'spot', 'done']);
    expect(component.steps.map((st) => st.shortLabel)).not.toContain('More');
    const labels = Array.from(fixture.nativeElement.querySelectorAll('.ap-step-label') as NodeListOf<HTMLElement>)
      .map((el) => el.textContent!.trim());
    expect(labels).toEqual([
      'Find Initial Goods.',
      'Find Initial Bads.',
      'Refine Boundary.',
      'Explore Diversity.',
      'Spot Check.',
      'Done!',
    ]);
  });

  it('leaves the Diversity step out when its goal is 0, the default (#5473)', () => {
    settings.set({ autopilot_goal_diversity: 0 });
    expect(component.steps.map((st) => st.phase)).toEqual(['good', 'bad', 'hard', 'spot', 'done']);
    settings.set(null);
    expect(component.steps.map((st) => st.phase)).toEqual(['good', 'bad', 'hard', 'spot', 'done']);
  });

  it('lists the More step when a walk is configured (#4282)', async () => {
    withWalk(autopilotState);
    fixture.componentRef.setInput('goodVotes', new Set());
    await settleZoneless(fixture);
    expect(component.steps.map((st) => st.phase)).toEqual(['good', 'bad', 'more', 'hard', 'new', 'spot', 'done']);
    expect(fixture.nativeElement.querySelectorAll('.ap-step').length).toBe(7);
  });

  it('should transition from good to bad phase', async () => {
    fixture.componentRef.setInput('goodVotes', new Set([1, 2, 3]));
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('bad');
  });

  it('should transition from bad straight to hard (#4740)', async () => {
    fixture.componentRef.setInput('goodVotes', goods(3));
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('bad');

    fixture.componentRef.setInput('badVotes', bads(4));
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('hard');
    expect(component.steps.find((st) => st.state === 'active')?.label).toBe('Refine Boundary.');
    expect(fixture.nativeElement.querySelector('.ap-step.active .ap-step-label').textContent.trim()).toBe('Refine Boundary.');
  });

  it('with a walk configured, should transition from bad to the more walk, then to hard at its target', async () => {
    withWalk(autopilotState);
    fixture.componentRef.setInput('goodVotes', goods(3));
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('bad');

    fixture.componentRef.setInput('badVotes', bads(4));
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('more');
    const more = component.steps.find((st: any) => st.phase === 'more');
    expect(more!.label).toBe('Find More Goods.');
    expect(more!.detail).toBe('3/20 good labels');

    fixture.componentRef.setInput('goodVotes', goods(20));
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('hard');
  });

  it('finishes the good step when its walk runs dry with one good (#4731)', async () => {
    fixture.componentRef.setInput('goodVotes', goods(1));
    await settleZoneless(fixture);
    const active = component.steps.find((st: any) => st.phase === 'good');
    expect(active!.light!.title).toContain('after 16 matches in a row that are not good');
    for (let n = 1; n <= 16; n++) {
      fixture.componentRef.setInput('badVotes', bads(n));
      await settleZoneless(fixture);
    }
    expect(component.state.phase).toBe('hard');
    expect(component.state.goodRanDry).toBe(true);
    expect(component.steps.find((st: any) => st.phase === 'good')!.state).toBe('done');
  });

  it('should transition from hard to new when smart+stable are green', async () => {
    // Advance to hard phase
    fixture.componentRef.setInput('goodVotes', goods(20));
    fixture.componentRef.setInput('badVotes', bads(4));
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('hard');

    fixture.componentRef.setInput('labelingStatus', {
      good_count: 0,
      bad_count: 0,
      total_count: 0,
      smart: { status: 'green' },
      stable: { status: 'green' },
      span: { status: '' },
    });
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('new');
  });

  it('should transition from new to done when span is green', async () => {
    // Advance to new phase
    fixture.componentRef.setInput('goodVotes', goods(20));
    fixture.componentRef.setInput('badVotes', bads(10));
    fixture.componentRef.setInput('labelingStatus', {
      good_count: 0,
      bad_count: 0,
      total_count: 0,
      smart: { status: 'green' },
      stable: { status: 'green' },
      span: { status: '' },
    });
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('new');

    fixture.componentRef.setInput('labelingStatus', {
      good_count: 0,
      bad_count: 0,
      total_count: 0,
      smart: { status: 'green' },
      stable: { status: 'green' },
      span: { status: 'green' },
    });
    await settleZoneless(fixture);
    closeDoneCheck();
  });

  it('makes Spot Check the active step while a check runs, and goes back to the step underneath', async () => {
    fixture.componentRef.setInput('goodVotes', goods(20));
    fixture.componentRef.setInput('badVotes', bads(5));
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('hard');
    autopilotState.beginSpotCheck('weak');
    await settleZoneless(fixture);
    const active = component.steps.find((st) => st.state === 'active')!;
    expect(active.phase).toBe('spot');
    expect(active.label).toBe('Spot Check.');
    expect(active.detail).toBe('Labels still overlap');
    expect(active.light!.color).toBe('yellow');
    autopilotState.endSpotCheck();
    await settleZoneless(fixture);
    expect(component.steps.find((st) => st.state === 'active')!.phase).toBe('hard');
  });

  it('should bounce from new back to hard when smart drops to yellow', async () => {
    // Advance to new phase
    fixture.componentRef.setInput('goodVotes', goods(20));
    fixture.componentRef.setInput('badVotes', bads(10));
    fixture.componentRef.setInput('labelingStatus', {
      good_count: 0,
      bad_count: 0,
      total_count: 0,
      smart: { status: 'green' },
      stable: { status: 'green' },
      span: { status: '' },
    });
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('new');

    // A surprise vote causes smart to drop
    fixture.componentRef.setInput('labelingStatus', {
      good_count: 0,
      bad_count: 0,
      total_count: 0,
      smart: { status: 'yellow' },
      stable: { status: 'green' },
      span: { status: 'yellow' },
    });
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('hard');
  });

  describe('step light (#4319)', () => {
    /** The active step's light colour, straight off the step model. */
    function activeLight(): string | undefined {
      return component.steps.find((st) => st.state === 'active')?.light?.color;
    }

    /** A labeling-status payload carrying the given indicator readings. */
    function status(smart: string, stable: string, span: Record<string, unknown>) {
      return { good_count: 0, bad_count: 0, total_count: 0, smart: { status: smart }, stable: { status: stable }, span };
    }

    it('gives the active step exactly one light and no other step a light', async () => {
      await settleZoneless(fixture);
      const lit = component.steps.filter((st) => st.light !== null);
      expect(lit.map((st) => st.phase)).toEqual(['good']);
      expect(fixture.nativeElement.querySelectorAll('.ap-light').length).toBe(1);
      expect(fixture.nativeElement.querySelectorAll('.ap-step.active .ap-light').length).toBe(1);
    });

    it('shows the light in the collapsed rail too', async () => {
      fixture.componentRef.setInput('collapsed', true);
      await settleZoneless(fixture);
      const lights = fixture.nativeElement.querySelectorAll('.collapsed-step.active .ap-light');
      expect(lights.length).toBe(1);
      expect(lights[0].getAttribute('data-color')).toBe('red');
    });

    it('count steps go red, then yellow at half the target', async () => {
      // Initial goods: target 3.
      expect(activeLight()).toBe('red');
      fixture.componentRef.setInput('goodVotes', goods(1));
      await settleZoneless(fixture);
      expect(activeLight()).toBe('red');
      fixture.componentRef.setInput('goodVotes', goods(2));
      await settleZoneless(fixture);
      expect(activeLight()).toBe('yellow');
      const rendered = fixture.nativeElement.querySelector('.ap-step.active .ap-light');
      expect(rendered.getAttribute('data-color')).toBe('yellow');
      expect(rendered.title).toContain('Yellow.');

      // Initial bads: target 4, a fresh light that starts red again.
      fixture.componentRef.setInput('goodVotes', goods(3));
      fixture.componentRef.setInput('badVotes', bads(1));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('bad');
      expect(activeLight()).toBe('red');
      fixture.componentRef.setInput('badVotes', bads(2));
      await settleZoneless(fixture);
      expect(activeLight()).toBe('yellow');

      // The quorum met, Bad hands straight to Boundary (#4740): no More step.
      fixture.componentRef.setInput('badVotes', bads(4));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('hard');
    });

    it('a configured walk\'s More step goes red, then yellow at half its target', async () => {
      withWalk(autopilotState);
      fixture.componentRef.setInput('goodVotes', goods(3));
      fixture.componentRef.setInput('badVotes', bads(4));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('more');
      expect(activeLight()).toBe('red');
      fixture.componentRef.setInput('goodVotes', goods(10));
      await settleZoneless(fixture);
      expect(activeLight()).toBe('yellow');
    });

    it('a count step capped to what a tiny dataset holds is paced against the cap', async () => {
      // 2 items: at most 2 goods, so one good is already halfway.
      fixture.componentRef.setInput('datasetSize', 2);
      fixture.componentRef.setInput('goodVotes', goods(1));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('good');
      expect(component.effGoodTarget).toBe(2);
      expect(activeLight()).toBe('yellow');
    });

    it('the boundary step shows the lower of Smart and Stable', async () => {
      fixture.componentRef.setInput('goodVotes', goods(20));
      fixture.componentRef.setInput('badVotes', bads(4));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('hard');
      // Nothing reported yet reads red.
      expect(activeLight()).toBe('red');

      fixture.componentRef.setInput('labelingStatus', status('yellow', 'red', { status: '' }));
      await settleZoneless(fixture);
      expect(activeLight()).toBe('red');

      fixture.componentRef.setInput('labelingStatus', status('green', 'yellow', { status: '' }));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('hard');
      expect(activeLight()).toBe('yellow');
      const light = component.steps.find((st) => st.phase === 'hard')!.light!;
      expect(light.title).toContain('Smart (green)');
      expect(light.title).toContain('Stable (yellow)');
    });

    it('the diversity step is paced against the Span green target', async () => {
      fixture.componentRef.setInput('goodVotes', goods(20));
      fixture.componentRef.setInput('badVotes', bads(10));
      fixture.componentRef.setInput(
        'labelingStatus',
        status('green', 'green', { status: 'yellow', diversity_level: 13, target: 40 }),
      );
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('new');
      // Past the backend's own yellow cutoff (10), but not yet halfway to 40.
      expect(activeLight()).toBe('red');
      const step = component.steps.find((st) => st.phase === 'new')!;
      expect(step.detail).toBe('Diversity: 13/40');
      expect(step.light!.title).toContain('cover');
      expect(step.light!.title).toContain('13 of the 40');

      fixture.componentRef.setInput(
        'labelingStatus',
        status('green', 'green', { status: 'yellow', diversity_level: 20, target: 40 }),
      );
      await settleZoneless(fixture);
      expect(activeLight()).toBe('yellow');

      // Green is the indicator's call, never the count's: the level can sit at
      // the target a poll ahead of the status that confirms it.
      fixture.componentRef.setInput(
        'labelingStatus',
        status('green', 'green', { status: 'yellow', diversity_level: 40, target: 40 }),
      );
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('new');
      expect(activeLight()).toBe('yellow');
    });

    it('the diversity step reads red until a target is reported', async () => {
      fixture.componentRef.setInput('goodVotes', goods(20));
      fixture.componentRef.setInput('badVotes', bads(10));
      fixture.componentRef.setInput('labelingStatus', status('green', 'green', { status: 'yellow' }));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('new');
      expect(activeLight()).toBe('red');
    });

    it('at Done the active step is green, drawn as the check a finished step keeps', async () => {
      fixture.componentRef.setInput('goodVotes', goods(20));
      fixture.componentRef.setInput('badVotes', bads(5));
      fixture.componentRef.setInput('labelingStatus', SPAN_SHORT);
      await settleZoneless(fixture);
      fixture.componentRef.setInput('labelingStatus', ALL_GREEN);
      await settleZoneless(fixture);
      closeDoneCheck();
      await settleZoneless(fixture);
      expect(component.steps.find((st) => st.state === 'active')?.phase).toBe('done');
      expect(activeLight()).toBe('green');

      // Red circle, yellow circle, green check: no green circle is ever drawn.
      const el: HTMLElement = fixture.nativeElement;
      expect(el.querySelectorAll('.ap-light').length).toBe(0);
      const activeCheck = el.querySelector('.ap-step.active .ap-check')!;
      expect(activeCheck).toBeTruthy();
      expect(activeCheck.getAttribute('aria-label')).toBe('Step progress: green');
      // ...and every finished step before it, Spot Check included, carries the same check.
      expect(el.querySelectorAll('.ap-step.done .ap-check').length).toBe(5);

      fixture.componentRef.setInput('collapsed', true);
      await settleZoneless(fixture);
      expect(el.querySelectorAll('.collapsed-step.active .ap-check').length).toBe(1);
      expect(el.querySelectorAll('.ap-light').length).toBe(0);
    });
  });

  describe('past Done (#4621)', () => {
    /** A labeling-status payload carrying the given indicator readings. */
    function status(smart: string, stable: string, span: string) {
      return { good_count: 0, bad_count: 0, total_count: 0, smart: { status: smart }, stable: { status: stable }, span: { status: span } };
    }

    function active() {
      return component.steps.find((st) => st.state === 'active')!;
    }

    it('keeps Done as the active step, checked, with no step after it (#5499)', async () => {
      reachDone();
      await settleZoneless(fixture);

      expect(component.steps.map((st) => st.phase)).toEqual(['good', 'bad', 'hard', 'new', 'spot', 'done']);
      expect(component.steps.slice(0, 5).every((st) => st.state === 'done')).toBe(true);
      const step = active();
      expect(step.phase).toBe('done');
      expect(step.label).toBe('Done!');
      expect(step.stepNumber).toBe(6);
      expect(step.detail).toBe('All indicators green');
      expect(step.light!.color).toBe('green');
      // Autopilot stops at Done (#5774), and says where to go: no "keep
      // labeling for more accuracy", which names no point at which to stop.
      expect(step.intent).toContain('Autopilot has stopped here');
      expect(step.intent).toContain('switch to Manual');
      expect(step.intent).not.toMatch(/keep labeling|keep improving|sharpen|optional/i);

      const el: HTMLElement = fixture.nativeElement;
      expect(el.querySelectorAll('.ap-step').length).toBe(6);
      expect(el.querySelector('.ap-step.active .ap-step-label')!.textContent!.trim()).toBe('Done!');
      expect(el.textContent).not.toContain('Keep Improving');
    });

    it('does not fall back to Refine Boundary when a vote knocks an indicator off green', async () => {
      reachDone();
      await settleZoneless(fixture);

      fixture.componentRef.setInput('goodVotes', goods(21));
      fixture.componentRef.setInput('labelingStatus', status('green', 'yellow', 'green'));
      await settleZoneless(fixture);
      // The phase underneath still follows the indicators: it decides the picks.
      expect(component.state.phase).toBe('hard');
      // ...but the panel stays put, on Done, and Done stays green (#5499).
      expect(component.steps.find((st) => st.phase === 'hard')!.state).toBe('done');
      const step = active();
      expect(step.phase).toBe('done');
      expect(step.detail).toBe('Detector trained');
      expect(step.light!.color).toBe('green');
      expect(step.light!.title).toContain('Done stays done');
      expect(step.light!.title).not.toMatch(/optional/i);
      // Autopilot offers nothing past Done (#5774), so the step names no picks.
      expect(step.detailTitle).toContain('Autopilot has stopped here');
      expect(step.detailTitle).not.toContain('near the cutoff');
      expect(step.intent).not.toContain('All quality indicators');
      expect(step.intent.match(/Autopilot has stopped here/g)).toHaveLength(1);
      const el: HTMLElement = fixture.nativeElement;
      expect(el.querySelectorAll('.ap-step').length).toBe(6);
      expect(el.querySelectorAll('.ap-light').length).toBe(0);

      // Back to green: the same step, saying what said Done again.
      fixture.componentRef.setInput('labelingStatus', ALL_GREEN);
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('done');
      expect(active().phase).toBe('done');
      expect(active().detail).toBe('All indicators green');
      expect(active().light!.color).toBe('green');
    });

    it('stays green while a light sits red past Done (#5499)', async () => {
      reachDone();
      await settleZoneless(fixture);

      fixture.componentRef.setInput('labelingStatus', status('green', 'green', 'red'));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('new');
      expect(active().phase).toBe('done');
      expect(active().detail).toBe('Detector trained');
      expect(active().light!.color).toBe('green');
      expect(active().detailTitle).toContain('Done stays done');

      fixture.componentRef.setInput('labelingStatus', status('red', 'red', 'red'));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('hard');
      expect(active().phase).toBe('done');
      expect(active().light!.color).toBe('green');
      expect(fixture.nativeElement.querySelectorAll('.ap-light').length).toBe(0);
    });

    it('stays on Done if a spot check starts past Done', async () => {
      // The Train view starts none past Done (#5774); the panel holds Done whatever the phase.
      reachDone();
      await settleZoneless(fixture);

      autopilotState.beginSpotCheck('weak');
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('spot');
      expect(active().phase).toBe('done');
      expect(active().detail).toBe('Detector trained');
    });

    it('names no Manual tab at Done under the Autopilot-only lock (#5774)', async () => {
      settings.set({ ...settings(), autopilot_only: true });
      reachDone();
      await settleZoneless(fixture);
      expect(active().intent).toContain('Autopilot has stopped here: export your results from the Dashboard.');
      expect(active().intent).not.toContain('Manual');
    });

    it('shows Done in the collapsed rail', async () => {
      reachDone();
      fixture.componentRef.setInput('collapsed', true);
      await settleZoneless(fixture);
      const label = fixture.nativeElement.querySelector('.collapsed-step.active .collapsed-step-label');
      expect(label.textContent.trim()).toBe('Done');
      expect(fixture.nativeElement.querySelectorAll('.collapsed-step').length).toBe(6);
    });

    it('goes back to the opening when votes fall back into it', async () => {
      reachDone();
      await settleZoneless(fixture);

      fixture.componentRef.setInput('goodVotes', goods(1));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('good');
      expect(component.steps.map((st) => st.phase)).toEqual(['good', 'bad', 'hard', 'new', 'spot', 'done']);
      expect(active().phase).toBe('good');
    });

    it('starts each new run off Done', async () => {
      reachDone();
      await settleZoneless(fixture);

      component.deactivate();
      component.activate();
      fixture.componentRef.setInput('labelingStatus', status('yellow', 'yellow', 'yellow'));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('hard');
      expect(component.steps.map((st) => st.phase)).toEqual(['good', 'bad', 'hard', 'new', 'spot', 'done']);
      expect(active().phase).toBe('hard');
    });
  });

  it('should deactivate autopilot', () => {
    vi.spyOn(component.stopped, 'emit');
    component.deactivate();
    expect(component.state.phase).toBe('idle');
    expect(component.running).toBe(false);
    expect(component.stopped.emit).toHaveBeenCalled();
  });

  it('should re-activate after deactivate', () => {
    component.deactivate();
    vi.spyOn(component.started, 'emit');
    component.activate();
    expect(component.state.phase).toBe('good');
    expect(component.running).toBe(true);
    expect(component.started.emit).toHaveBeenCalled();
  });

  it('should not re-activate if already running', () => {
    vi.spyOn(component.started, 'emit');
    component.activate();
    expect(component.started.emit).not.toHaveBeenCalled();
  });

  it('should regress from hard to good when vote counts drop to zero', async () => {
    // Advance to hard phase with sufficient votes
    fixture.componentRef.setInput('goodVotes', goods(20));
    fixture.componentRef.setInput('badVotes', bads(4));
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('hard');

    // Votes are cleared (e.g. new detector session); phase should regress
    fixture.componentRef.setInput('goodVotes', new Set());
    fixture.componentRef.setInput('badVotes', new Set());
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('good');
  });

  it('should regress from hard to bad when good count drops below threshold', async () => {
    fixture.componentRef.setInput('goodVotes', goods(20));
    fixture.componentRef.setInput('badVotes', bads(4));
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('hard');

    // Good votes drop below threshold but bad are still sufficient
    fixture.componentRef.setInput('goodVotes', goods(1));
    fixture.componentRef.setInput('badVotes', bads(4));
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('good');
  });

  describe('vote counter (#5539)', () => {
    function counter(selector: string): HTMLElement {
      return fixture.nativeElement.querySelector(selector) as HTMLElement;
    }

    async function fold(): Promise<void> {
      fixture.componentRef.setInput('collapsed', true);
      await settleZoneless(fixture);
    }

    it('counts every vote on this dataset, Goods and Bads together, on the folded strip', async () => {
      await fold();
      expect(counter('.collapsed-vote-count').textContent!.trim()).toBe('0 votes');
      fixture.componentRef.setInput('goodVotes', goods(1));
      await settleZoneless(fixture);
      expect(counter('.collapsed-vote-count').textContent!.trim()).toBe('1 vote');
      fixture.componentRef.setInput('goodVotes', goods(3));
      fixture.componentRef.setInput('badVotes', bads(39));
      await settleZoneless(fixture);
      expect(counter('.collapsed-vote-count').textContent!.trim()).toBe('42 votes');
    });

    it('says how many votes a run tends to take, and the most Autopilot asks for', async () => {
      await fold();
      expect(counter('.collapsed-vote-count').title).toBe(
        `Your votes on this dataset. Most detectors are trained within ${TYPICAL_DONE_VOTES} votes, `
          + `and Autopilot never asks for more than ${STOP_CAP_VOTES}.`,
      );
    });

    it('stays up once nothing is left to label', async () => {
      fixture.componentRef.setInput('datasetSize', 1);
      fixture.componentRef.setInput('goodVotes', goods(1));
      await fold();
      expect(component.exhausted).toBe(true);
      expect(counter('.collapsed-vote-count').textContent!.trim()).toBe('1 vote');
    });

    it('shows in the collapsed rail, under the toggle', async () => {
      fixture.componentRef.setInput('goodVotes', goods(3));
      fixture.componentRef.setInput('badVotes', bads(9));
      await fold();
      const rail = counter('.collapsed-steps');
      const folded = counter('.collapsed-steps .collapsed-vote-count');
      expect(folded.textContent!.trim()).toBe('12 votes');
      expect(folded.title).toBe(component.voteCountTitle);
      expect(rail.children[1]).toBe(folded);
    });

    // #5772: open, the count is the Train header's "from this dataset", under
    // the dataset name, so the panel's head holds only its toggle.
    it('leaves the open panel to the Train header (#5772)', async () => {
      fixture.componentRef.setInput('goodVotes', goods(3));
      await settleZoneless(fixture);
      const header = counter('.autopilot-header');
      expect(header.textContent!.trim()).not.toContain('vote');
      expect(header.querySelectorAll('button.collapse-toggle').length).toBe(1);
    });
  });

  it('should show tooltip on each step label via title attribute', () => {
    const stepLabels = fixture.nativeElement.querySelectorAll('.ap-step-label');
    expect(stepLabels.length).toBe(6);
    // Active step (phase 1) leads with phase intent and ends with reselect hint
    expect(stepLabels[0].title).toContain('Phase 1');
    expect(stepLabels[0].title).toContain('Find initial goods');
    expect(stepLabels[0].title).toContain('reselect');
    // Future steps show phase intent only
    expect(stepLabels[1].title).toContain('Phase 2');
    expect(stepLabels[1].title).toContain('Find initial bads');
    // No More step since #4740: Boundary is phase 3.
    expect(stepLabels[2].title).toContain('Phase 3');
    expect(stepLabels[2].title).toContain('Refine the cutoff');
    expect(stepLabels[3].title).toContain('Phase 4');
    expect(stepLabels[3].title).toContain('Cover a broad mix');
    expect(stepLabels[4].title).toContain('Phase 5');
    expect(stepLabels[4].title).toContain('Spot check the line');
  });

  it('should show the More step as phase 3 when a walk is configured', async () => {
    withWalk(autopilotState);
    fixture.componentRef.setInput('goodVotes', new Set());
    await settleZoneless(fixture);
    const stepLabels = fixture.nativeElement.querySelectorAll('.ap-step-label');
    expect(stepLabels.length).toBe(7);
    expect(stepLabels[2].title).toContain('Phase 3');
    expect(stepLabels[2].title).toContain('Find more goods');
    expect(stepLabels[3].title).toContain('Phase 4');
    expect(stepLabels[3].title).toContain('Refine the cutoff');
    expect(stepLabels[4].title).toContain('Cover a broad mix');
  });

  it('should show phase intent tooltip on each collapsed-step dot', async () => {
    fixture.componentRef.setInput('collapsed', true);
    await settleZoneless(fixture);
    const dots = fixture.nativeElement.querySelectorAll('.collapsed-step');
    expect(dots.length).toBe(6);
    expect(dots[0].title).toContain('Phase 1');
    expect(dots[0].title).toContain('Find initial goods');
    expect(dots[0].title).toContain('reselect');
    expect(dots[2].title).toContain('Phase 3');
    expect(dots[2].title).toContain('Refine the cutoff');
    expect(dots[2].title).toContain('uncertain items');
    expect(dots[3].title).toContain('Phase 4');
    expect(dots[3].title).toContain('Cover a broad mix');
  });

  it('should emit refocus when clicking the active step', async () => {
    vi.spyOn(component.refocus, 'emit');
    await settleZoneless(fixture);
    const activeStep = fixture.nativeElement.querySelector('.ap-step.active');
    activeStep.click();
    expect(component.refocus.emit).toHaveBeenCalled();
  });

  it('should not emit refocus when clicking a future step', async () => {
    vi.spyOn(component.refocus, 'emit');
    await settleZoneless(fixture);
    const futureSteps = fixture.nativeElement.querySelectorAll('.ap-step.future');
    futureSteps[0].click();
    expect(component.refocus.emit).not.toHaveBeenCalled();
  });

  it('activate without labelset labels should not enter retrain mode', async () => {
    autopilotState.clear();
    const fresh = TestBed.createComponent(AutopilotPanelComponent);
    fresh.componentRef.setInput('labelsetGoodCount', 0);
    fresh.componentRef.setInput('labelsetBadCount', 0);
    await settleZoneless(fresh);
    expect(fresh.componentInstance.state.retrainMode).toBe(false);
  });

  it('activate with detector labels from another dataset should enter retrain mode', async () => {
    autopilotState.clear();
    const fresh = TestBed.createComponent(AutopilotPanelComponent);
    // Simulate "trained on DatasetA, switched to DatasetB with 0 votes here":
    // current-dataset goodVotes/badVotes empty, but labelset counts positive.
    fresh.componentRef.setInput('labelsetGoodCount', 5);
    fresh.componentRef.setInput('labelsetBadCount', 4);
    fresh.componentRef.setInput('goodVotes', new Set());
    fresh.componentRef.setInput('badVotes', new Set());
    await settleZoneless(fresh);
    expect(fresh.componentInstance.state.retrainMode).toBe(true);
    // Still in 'good' phase since current-dataset votes are below threshold.
    expect(fresh.componentInstance.state.phase).toBe('good');
  });

  it('should mark current step as active and future steps as future', () => {
    const steps = component.steps;
    expect(steps[0].state).toBe('active');
    expect(steps[1].state).toBe('future');
    expect(steps[2].state).toBe('future');
  });

  it('caps the good-phase target for display on a tiny dataset', () => {
    fixture.componentRef.setInput('datasetSize', 1);
    fixture.componentRef.setInput('goodVotes', new Set());
    fixture.componentRef.setInput('badVotes', new Set());
    // Default target is 3, but a 1-item dataset can supply at most 1 good.
    expect(component.effGoodTarget).toBe(1);
  });

  it('reaches the exhausted state and renders a note when a 1-item dataset is labeled', async () => {
    // Drive the inputs the way the template binding does, so OnPush re-renders
    // and the phase-transition effect fires the dataset-size-aware phase check.
    fixture.componentRef.setInput('datasetSize', 1);
    fixture.componentRef.setInput('goodVotes', new Set([1]));
    fixture.componentRef.setInput('badVotes', new Set());
    await settleZoneless(fixture);
    expect(component.state.phase).toBe('exhausted');
    expect(component.exhausted).toBe(true);
    const note = fixture.nativeElement.querySelector('.autopilot-exhausted');
    expect(note).toBeTruthy();
    expect(note.textContent).toContain('Nothing left to label');
    // The five-step list is replaced by the terminal note.
    expect(fixture.nativeElement.querySelectorAll('.ap-step').length).toBe(0);
  });

  describe("Done on the labels line's level (#4878)", () => {
    /** Span short of green, but the line already expects Done's level of F-beta. */
    const LEVEL_MET = { ...SPAN_SHORT, stop_rule: 'lights', level: { expected_fbeta: 0.62, level: 0.5, met: true } };

    it('reaches Done with a light short of green, and says what it read instead of "all green"', async () => {
      fixture.componentRef.setInput('votesLoaded', true);
      fixture.componentRef.setInput('goodVotes', goods(20));
      fixture.componentRef.setInput('badVotes', bads(5));
      fixture.componentRef.setInput('labelingStatus', SPAN_SHORT);
      TestBed.tick();
      fixture.componentRef.setInput('labelingStatus', LEVEL_MET);
      TestBed.tick();
      closeDoneCheck();
      await settleZoneless(fixture);

      expect(autopilotState.handoff()).toEqual({ kind: 'done', votes: 25 });
      const done = component.steps.find((st) => st.state === 'active')!;
      expect(done.phase).toBe('done');
      expect(done.detail).toBe('Expected F-beta 0.62');
      // Span is short of green, but Done is green (#5499).
      expect(done.light!.color).toBe('green');
      expect(done.light!.title).toContain('expects an F-beta of 0.62 at your balance');
      expect(done.helpText).toContain('expects an F-beta of 0.62 at your balance');
      expect(done.helpText).not.toContain('All quality indicators are green');
      expect(done.intent).toContain('expects an F-beta of 0.62 at your balance');
    });

    it('keeps "all green" when every light is green, met level or not', async () => {
      reachDone();
      fixture.componentRef.setInput('labelingStatus', { ...ALL_GREEN, level: { expected_fbeta: 0.9, level: 0.5, met: true } });
      await settleZoneless(fixture);
      expect(component.steps.find((st) => st.state === 'active')!.detail).toBe('All indicators green');
      expect(component.steps.find((st) => st.phase === 'done')!.helpText).toContain('All quality indicators are green');
    });
  });

  describe('Done on the click cap (#4903)', () => {
    it('reaches Done at the cap with a light short and the level unmet, and says why', async () => {
      fixture.componentRef.setInput('votesLoaded', true);
      fixture.componentRef.setInput('goodVotes', goods(100));
      fixture.componentRef.setInput('badVotes', bads(STOP_CAP_VOTES - 101));
      fixture.componentRef.setInput('labelingStatus', SPAN_SHORT);
      TestBed.tick();
      expect(autopilotState.state.phase).toBe('new');
      fixture.componentRef.setInput('badVotes', bads(STOP_CAP_VOTES - 100));
      TestBed.tick();
      closeDoneCheck();
      await settleZoneless(fixture);

      expect(autopilotState.handoff()).toEqual({ kind: 'done', votes: STOP_CAP_VOTES });
      const done = component.steps.find((st) => st.state === 'active')!;
      expect(done.phase).toBe('done');
      expect(done.detail).toBe(`${STOP_CAP_VOTES} votes`);
      // Span is short of green, and the cap holds the phase at Done: green (#5499).
      expect(done.light!.color).toBe('green');
      expect(done.helpText).toContain('as many as Autopilot asks for');
      expect(done.helpText).not.toContain('All quality indicators are green');
      expect(done.intent).toContain('as many as Autopilot asks for');
    });

    it("quotes the level, not the cap, when the level is met too", async () => {
      fixture.componentRef.setInput('votesLoaded', true);
      fixture.componentRef.setInput('goodVotes', goods(100));
      fixture.componentRef.setInput('badVotes', bads(STOP_CAP_VOTES - 100));
      fixture.componentRef.setInput('labelingStatus', SPAN_SHORT);
      TestBed.tick();
      fixture.componentRef.setInput('labelingStatus', {
        ...SPAN_SHORT, stop_rule: 'lights', level: { expected_fbeta: 0.62, level: 0.5, met: true },
      });
      TestBed.tick();
      closeDoneCheck();
      await settleZoneless(fixture);
      expect(component.steps.find((st) => st.state === 'active')!.detail).toBe('Expected F-beta 0.62');
    });
  });

  describe('the click cap in the opening (#4903)', () => {
    it('says Autopilot has stopped, with the Goods it found, and keeps the steps', async () => {
      fixture.componentRef.setInput('votesLoaded', true);
      fixture.componentRef.setInput('goodVotes', new Set());
      fixture.componentRef.setInput('badVotes', bads(STOP_CAP_VOTES - 1));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('good');
      expect(fixture.nativeElement.querySelector('.autopilot-capped')).toBeNull();

      fixture.componentRef.setInput('badVotes', bads(STOP_CAP_VOTES));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('good');
      const note = fixture.nativeElement.querySelector('.autopilot-capped');
      expect(note).toBeTruthy();
      expect(note.textContent).toContain('Autopilot has stopped');
      expect(note.textContent).toContain(`In ${STOP_CAP_VOTES} votes it found 0 of the 3 Goods`);
      expect(fixture.nativeElement.querySelectorAll('.ap-step').length).toBeGreaterThan(0);
      expect(autopilotState.handoff()).toBeNull();
    });
  });

  describe('completion hand-off', () => {
    it("raises Toasty's hand-off and moves nobody (#4680)", async () => {
      const router = TestBed.inject(Router);
      const navigate = vi.spyOn(router, 'navigate').mockResolvedValue(true);
      reachDone();
      await settleZoneless(fixture);

      expect(component.state.phase).toBe('done');
      // 20 Good + 5 Bad: the vote total it went up at.
      expect(autopilotState.handoff()).toEqual({ kind: 'done', votes: 25 });
      // No dialog, and nothing on a timer: the user is never moved without asking.
      expect(fixture.nativeElement.querySelector('vt-modal')).toBeNull();
      expect(navigate).not.toHaveBeenCalled();
    });

    it('raises it on a detector made from a media example (#5229)', async () => {
      // A Face detector starts from a face picked as its example: a Good in its
      // labelset, and a vote on this dataset, before the run casts any (#3045).
      fixture.componentRef.setInput('labelsetGoodCount', 1);
      fixture.componentRef.setInput('labelsetBadCount', 0);
      fixture.componentRef.setInput('votesLoaded', true);
      fixture.componentRef.setInput('goodVotes', new Set([1]));
      await settleZoneless(fixture);
      expect(autopilotState.startedUntrained()).toBe(true);

      reachDone();
      await settleZoneless(fixture);
      expect(autopilotState.handoff()).toEqual({ kind: 'done', votes: 25 });

      // The check's votes retrain the detector and a light falls off green: the
      // panel stays on Done, and Toasty has said Done.
      fixture.componentRef.setInput('labelingStatus', SPAN_SHORT);
      await settleZoneless(fixture);
      expect(component.steps.find((st) => st.state === 'active')!.phase).toBe('done');
      expect(autopilotState.handoff()).toEqual({ kind: 'done', votes: 25 });
    });

    it('drops the hand-off on the next vote: voting on is the answer', async () => {
      reachDone();
      await settleZoneless(fixture);
      expect(autopilotState.handoff()).toBeTruthy();

      fixture.componentRef.setInput('goodVotes', goods(21));
      await settleZoneless(fixture);
      expect(autopilotState.handoff()).toBeNull();
    });

    it('drops the hand-off when Autopilot is stopped', async () => {
      reachDone();
      await settleZoneless(fixture);
      component.deactivate();
      expect(autopilotState.handoff()).toBeNull();
    });

    it('announces the exhausted state too', async () => {
      fixture.componentRef.setInput('labelsetGoodCount', 0);
      fixture.componentRef.setInput('labelsetBadCount', 0);
      fixture.componentRef.setInput('votesLoaded', true);
      fixture.componentRef.setInput('datasetSize', 1);
      fixture.componentRef.setInput('goodVotes', new Set([1]));
      await settleZoneless(fixture);

      expect(component.state.phase).toBe('exhausted');
      expect(autopilotState.handoff()?.kind).toBe('all-labeled');
    });

    describe('Done with nothing left to label (#5151)', () => {
      it('says everything is labeled when the check before Done deals the last item', async () => {
        fixture.componentRef.setInput('votesLoaded', true);
        fixture.componentRef.setInput('datasetSize', 26);
        fixture.componentRef.setInput('goodVotes', goods(20));
        fixture.componentRef.setInput('badVotes', bads(5));
        fixture.componentRef.setInput('labelingStatus', SPAN_SHORT);
        TestBed.tick();
        fixture.componentRef.setInput('labelingStatus', ALL_GREEN);
        TestBed.tick();
        expect(autopilotState.state.phase).toBe('spot');
        autopilotState.beginSpotCheck('done');
        // The check's pick is the one item left, and the user labels it.
        fixture.componentRef.setInput('badVotes', bads(6));
        TestBed.tick();
        autopilotState.endSpotCheck();
        await settleZoneless(fixture);

        expect(component.state.phase).toBe('done');
        expect(autopilotState.handoff()).toEqual({ kind: 'all-labeled', votes: 26 });
      });

      it('says everything is labeled when the vote that takes the last item reaches the cap', async () => {
        fixture.componentRef.setInput('votesLoaded', true);
        fixture.componentRef.setInput('datasetSize', STOP_CAP_VOTES);
        fixture.componentRef.setInput('goodVotes', goods(100));
        fixture.componentRef.setInput('badVotes', bads(STOP_CAP_VOTES - 101));
        fixture.componentRef.setInput('labelingStatus', SPAN_SHORT);
        TestBed.tick();
        expect(autopilotState.state.phase).toBe('new');
        fixture.componentRef.setInput('badVotes', bads(STOP_CAP_VOTES - 100));
        await settleZoneless(fixture);

        // Nothing left to check either: straight to Done, no Spot Check.
        expect(component.state.phase).toBe('done');
        expect(autopilotState.handoff()).toEqual({ kind: 'all-labeled', votes: STOP_CAP_VOTES });
      });

      it('still says keep clicking when an item is left', async () => {
        // reachDone casts 25 votes, so two items stay unlabeled.
        fixture.componentRef.setInput('datasetSize', 27);
        reachDone();
        await settleZoneless(fixture);
        expect(autopilotState.handoff()).toEqual({ kind: 'done', votes: 25 });
      });
    });

    it('does not announce again when the user returns to the Train window', async () => {
      reachDone();
      await settleZoneless(fixture);
      expect(autopilotState.handoff()).toBeTruthy();

      // Leaving and coming back rebuilds the panel and (via label-view) clears
      // the service, so this is a brand-new run — but the detector it finds is
      // already trained, which is the whole point: the user came back to keep
      // working, not to be told to leave again (#3201).
      fixture.destroy();
      autopilotState.clear();

      const revisit = TestBed.createComponent(AutopilotPanelComponent);
      revisit.componentRef.setInput('labelsetGoodCount', 5);
      revisit.componentRef.setInput('labelsetBadCount', 5);
      revisit.componentRef.setInput('votesLoaded', true);
      revisit.componentRef.setInput('goodVotes', goods(20));
      revisit.componentRef.setInput('badVotes', bads(5));
      revisit.componentRef.setInput('labelingStatus', ALL_GREEN);
      await settleZoneless(revisit);
      // It opened on a finished detector: no check before Done either.
      expect(autopilotState.state.doneChecked).toBe(true);

      expect(revisit.componentInstance.state.phase).toBe('done');
      expect(autopilotState.handoff()).toBeNull();
    });

    it('does not announce for a detector that started partially trained', async () => {
      autopilotState.clear();
      const fresh = TestBed.createComponent(AutopilotPanelComponent);
      // Trained on DatasetA, now continuing on DatasetB: no votes here yet, but
      // the labelset carries the earlier ones.
      fresh.componentRef.setInput('labelsetGoodCount', 7);
      fresh.componentRef.setInput('labelsetBadCount', 6);
      fresh.componentRef.setInput('votesLoaded', true);
      await settleZoneless(fresh);
      expect(fresh.componentInstance.state.retrainMode).toBe(true);

      // ...and it finishes here too. Still no hand-off: this detector was
      // already trained when the run started.
      fresh.componentRef.setInput('goodVotes', goods(20));
      fresh.componentRef.setInput('badVotes', bads(5));
      fresh.componentRef.setInput('labelingStatus', SPAN_SHORT);
      await settleZoneless(fresh);
      fresh.componentRef.setInput('labelingStatus', ALL_GREEN);
      await settleZoneless(fresh);
      closeDoneCheck();
      await settleZoneless(fresh);

      expect(fresh.componentInstance.state.phase).toBe('done');
      expect(autopilotState.handoff()).toBeNull();
    });

    it('re-reads the labelset when the active pair changes mid-run', async () => {
      // Switching detector clears the votes (votesLoaded → false) without
      // stopping autopilot, so the reading taken for the previous detector must
      // not decide the hand-off for the new one.
      fixture.componentRef.setInput('votesLoaded', true);
      fixture.componentRef.setInput('labelsetGoodCount', 0);
      fixture.componentRef.setInput('labelsetBadCount', 0);
      fixture.componentRef.setInput('goodVotes', new Set([1, 2, 3]));
      await settleZoneless(fixture);
      expect(autopilotState.shouldAnnounceCompletion).toBe(true);

      fixture.componentRef.setInput('votesLoaded', false);
      fixture.componentRef.setInput('goodVotes', new Set());
      await settleZoneless(fixture);

      // The new pair's detector is already trained: no hand-off is owed here.
      fixture.componentRef.setInput('votesLoaded', true);
      fixture.componentRef.setInput('labelsetGoodCount', 9);
      fixture.componentRef.setInput('labelsetBadCount', 9);
      fixture.componentRef.setInput('goodVotes', goods(20));
      fixture.componentRef.setInput('badVotes', bads(5));
      fixture.componentRef.setInput('labelingStatus', SPAN_SHORT);
      await settleZoneless(fixture);
      fixture.componentRef.setInput('labelingStatus', ALL_GREEN);
      await settleZoneless(fixture);
      closeDoneCheck();
      await settleZoneless(fixture);

      expect(component.state.phase).toBe('done');
      expect(autopilotState.handoff()).toBeNull();
    });

    it('holds the hand-off until the labelset has actually loaded', async () => {
      autopilotState.clear();
      const pending = TestBed.createComponent(AutopilotPanelComponent);
      // votesLoaded still false: the 0/0 labelset counts are defaults, not
      // facts, so we must not read them as "brand-new detector" and announce.
      pending.componentRef.setInput('votesLoaded', false);
      pending.componentRef.setInput('goodVotes', goods(20));
      pending.componentRef.setInput('badVotes', bads(5));
      pending.componentRef.setInput('labelingStatus', SPAN_SHORT);
      await settleZoneless(pending);
      pending.componentRef.setInput('labelingStatus', ALL_GREEN);
      await settleZoneless(pending);
      closeDoneCheck();
      await settleZoneless(pending);

      expect(pending.componentInstance.state.phase).toBe('done');
      expect(autopilotState.handoff()).toBeNull();
    });
  });

  describe('on a document dataset (#4488)', () => {
    const off = { status: 'off' };
    const DOCUMENT = {
      good_count: 0,
      bad_count: 0,
      total_count: 0,
      smart: off,
      stable: off,
      span: off,
      stop_rule: 'dry_run',
      dry_run: { status: 'red', run: 0, target: 16 },
    };

    async function enterWalk(): Promise<void> {
      fixture.componentRef.setInput('votesLoaded', true);
      fixture.componentRef.setInput('labelingStatus', DOCUMENT);
      fixture.componentRef.setInput('goodVotes', goods(3));
      fixture.componentRef.setInput('badVotes', bads(4));
      await settleZoneless(fixture);
      expect(component.state.phase).toBe('more');
    }

    it('has no Boundary or Diversity step', async () => {
      await enterWalk();
      expect(component.steps.map((st) => st.phase)).toEqual(['good', 'bad', 'more', 'done']);
    });

    it('lights the walk by its run of misses', async () => {
      await enterWalk();
      for (let n = 5; n <= 12; n++) {
        fixture.componentRef.setInput('badVotes', bads(n));
        await settleZoneless(fixture);
      }
      const more = component.steps.find((st) => st.phase === 'more');
      expect(more?.detail).toBe('8/16 in a row not good');
      expect(more?.light?.color).toBe('yellow');
    });

    it('hands off as trained when the walk runs dry', async () => {
      await enterWalk();
      for (let n = 5; n <= 20; n++) {
        fixture.componentRef.setInput('badVotes', bads(n));
        await settleZoneless(fixture);
      }
      expect(component.state.phase).toBe('done');
      expect(autopilotState.handoff()).toMatchObject({ kind: 'done' });
      // Done is the last step here too, and nothing undoes a dry run.
      expect(component.steps.map((st) => st.phase)).toEqual(['good', 'bad', 'more', 'done']);
      expect(component.steps.find((st) => st.state === 'active')?.phase).toBe('done');
    });
  });

  it('does not exhaust while the dataset size is unknown (datasetSize 0)', async () => {
    fixture.componentRef.setInput('datasetSize', 0);
    fixture.componentRef.setInput('goodVotes', new Set([1]));
    fixture.componentRef.setInput('badVotes', new Set());
    await settleZoneless(fixture);
    // Unknown size → uncapped → 1 good is not enough, still in good phase.
    expect(component.state.phase).toBe('good');
  });
});
