import { ComponentFixture, TestBed } from '@angular/core/testing';
import { HttpTestingController } from '@angular/common/http/testing';

import { LineTestStageComponent } from './line-test-stage.component';
import { LineTestSessionService } from '../../../services/line-test-session.service';
import { PairScopeService } from '../../../services/pair-scope.service';
import { KeyboardService, type KeyboardAction } from '../../../services/keyboard.service';
import { VoteStateService } from '../../../services/vote-state.service';
import { CORRECTIONS_READ_ONLY_HINT } from '../../../utils/detector-sharing';
import { configureZoneless } from '../../../testing/zoneless-testbed';
import { settleZoneless } from '../../../testing/settle-resource';
import { provideHttpTesting } from '../../../testing/test-providers';
import { estimate, wireDone, wireLineTest, wireTest, wireVotes } from '../../../testing/line-test';
import type { LineTestResponse } from '../../../generated/api-client/models/line-test-response';

describe('LineTestStageComponent (#4524)', () => {
  let fixture: ComponentFixture<LineTestStageComponent>;
  let session: LineTestSessionService;
  let httpMock: HttpTestingController;
  let keyboard: KeyboardService;

  beforeEach(async () => {
    await configureZoneless({
      imports: [LineTestStageComponent],
      providers: [...provideHttpTesting(), PairScopeService, LineTestSessionService],
    }).compileComponents();
    keyboard = TestBed.inject(KeyboardService);
    keyboard.start();
    vi.spyOn(TestBed.inject(VoteStateService), 'loadVotes').mockImplementation(() => undefined);
    fixture = TestBed.createComponent(LineTestStageComponent);
    session = TestBed.inject(LineTestSessionService);
    httpMock = TestBed.inject(HttpTestingController);
    await settleZoneless(fixture);
  });

  afterEach(() => {
    fixture.destroy();
    keyboard.stop();
    // A round's picks are fetched in a batch for the viewer; nothing here reads it.
    httpMock.match('/api/medias/batch').forEach((req) => req.flush([]));
    httpMock.verify();
  });

  const el = () => fixture.nativeElement as HTMLElement;

  function press(key: string): void {
    document.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true }));
  }

  it('waits on the line before a test exists', () => {
    expect(el().querySelector('.stage-heading')!.textContent).toContain('Drawing picks');
  });

  it('says the scores are gone, in the server words, and offers Score again (#5730)', async () => {
    const scoreAgain = vi.fn();
    fixture.componentInstance.scoreAgain.subscribe(scoreAgain);
    const message =
      'Nothing to test: the detector was used on "photos" after this dataset was scored, which dropped its scores here. Score the dataset again.';
    session.start();
    httpMock
      .expectOne('/api/line-test/start')
      .flush(
        { code: 409, message, error_code: 'find_pass_missing', used_on: 'photos' },
        { status: 409, statusText: 'Conflict' },
      );
    await settleZoneless(fixture);

    expect(el().querySelector('.stage-heading')!.textContent).toContain('The scores are gone');
    expect(el().querySelector('.stage-body')!.textContent).toBe(message);
    // Said once, not again as the generic error line.
    expect(el().querySelector('.error-text')).toBeNull();
    const button = Array.from(el().querySelectorAll('button')).find((b) => b.textContent?.trim() === 'Score again');
    button!.click();
    expect(scoreAgain).toHaveBeenCalledTimes(1);
  });

  it('never shows a pick: the centre panel votes them, as everywhere else (#5502)', async () => {
    session.start();
    httpMock.expectOne('/api/line-test/start').flush(wireLineTest(wireTest({ picks: [51, 36, 41] })));
    await settleZoneless(fixture);
    expect(el().querySelector('vt-image-viewer, vt-voting-overlay')).toBeNull();
    expect(el().textContent).not.toMatch(/Checking the|drawn at random|Arrow keys/);
  });

  /** The verdict's form as [label, value] rows. */
  function verdictForm(): string[][] {
    const form = el().querySelector('.verdict-card .verdict-form')!;
    const values = Array.from(form.querySelectorAll('dd')).map((dd) => dd.textContent!.trim());
    return Array.from(form.querySelectorAll('dt')).map((dt, i) => [dt.textContent!.trim(), values[i]]);
  }

  async function done(response: LineTestResponse): Promise<void> {
    session.load();
    httpMock.expectOne('/api/line-test').flush(response);
    await settleZoneless(fixture);
  }

  it('says the test is done, with Toasty pointing at AutoFind and the Review tab (#4807)', async () => {
    await done(wireLineTest(wireDone()));
    expect(el().querySelector('.stage-heading')!.textContent).toContain('Test done');
    expect(el().querySelector('.stage-body')).toBeNull();
    const hint = el().querySelector('vt-toasty-hint');
    expect(hint?.getAttribute('hintId')).toBe('test-done');
    expect(hint?.textContent).toContain('AutoFind');
    expect(hint?.textContent).toContain('Review');
  });

  it('at Done is the verdict, with its exits and the Threshold leaning on the presets (#5100)', async () => {
    const presets = [
      { beta: 0.25, count: 31, precision: estimate(0.9, 0.75, 1), recall: estimate(0.3, 0.2, 0.4), fbeta: estimate(0.5, 0.4, 0.6), found: 'about a quarter of them found' },
      { beta: 1, count: 64, precision: estimate(0.75, 0.55, 0.95), recall: estimate(0.5, 0.3, 0.7), fbeta: estimate(0.6, 0.45, 0.78), found: 'about half of them found' },
      { beta: 4, count: 128, precision: estimate(0.5, 0.35, 0.65), recall: estimate(0.8, 0.6, 0.95), fbeta: estimate(0.7, 0.55, 0.85), found: 'about three quarters of them found' },
    ];
    await done(wireLineTest(wireDone(), { presets }));
    const card = el().querySelector('.verdict-card') as HTMLElement;
    expect(card.querySelector('.section-title')!.textContent).toContain('Verdict');
    // A form, not a sentence (#5503): each measured value on its own labelled row.
    expect(verdictForm()).toEqual([
      ['Line Keeps', '64'],
      ['Fraction Correct', '75 ± 20%'],
      ['Fraction Found', '50 ± 20%'],
    ]);
    expect(card.querySelector('.verdict-note')!.textContent).toContain('what AutoFind would ship');
    const exits = Array.from(card.querySelectorAll('.exit-btn')).map((b) => b.textContent!.trim());
    expect(exits).toEqual(['Move to AutoFind', 'Add Corrections and retrain']);

    const rows = Array.from(card.querySelectorAll('.presets tbody tr')) as HTMLElement[];
    expect(rows.map((r) => r.querySelector('.preset-btn')!.textContent!.trim())).toEqual(['False Positives', 'Between', 'False Negatives']);
    expect(rows[1].classList.contains('current')).toBe(true);
    expect((rows[1].querySelector('.preset-btn') as HTMLButtonElement).disabled).toBe(true);
    expect(rows[0].textContent).toContain('128');
    expect(rows[0].textContent).toContain('50 ± 15%');

    const said: string[] = [];
    fixture.componentInstance.lean.subscribe((b) => said.push(`lean ${b}`));
    fixture.componentInstance.moveToAutoFind.subscribe(() => said.push('autofind'));
    fixture.componentInstance.addCorrections.subscribe(() => said.push('corrections'));
    (rows[0].querySelector('.preset-btn') as HTMLButtonElement).click();
    (card.querySelector('.exit-btn.btn--primary') as HTMLButtonElement).click();
    (card.querySelector('.exit-btn.btn--secondary') as HTMLButtonElement).click();
    expect(said).toEqual(['lean 4', 'autofind', 'corrections']);
  });

  it("at Done on a received detector, turns Add Corrections off and keeps the other exits (#5721)", async () => {
    fixture.componentRef.setInput('readOnly', true);
    await done(wireLineTest(wireDone()));
    const card = el().querySelector('.verdict-card') as HTMLElement;
    const corrections = card.querySelector('.exit-btn.btn--secondary') as HTMLButtonElement;
    expect(corrections.disabled).toBe(true);
    expect(corrections.title).toBe(CORRECTIONS_READ_ONLY_HINT);
    expect((card.querySelector('.exit-btn.btn--primary') as HTMLButtonElement).disabled).toBe(false);
    const said: string[] = [];
    fixture.componentInstance.addCorrections.subscribe(() => said.push('corrections'));
    corrections.click();
    expect(said).toEqual([]);
  });

  it('with no class model reads Fraction Found in the verdict in words only (#4542)', async () => {
    await done(wireLineTest(wireDone({ class_model: false })));
    expect(verdictForm()).toEqual([
      ['Line Keeps', '64'],
      ['Fraction Correct', '75 ± 20%'],
      ['Fraction Found', 'About half of them found'],
    ]);
  });

  it('says over the verdict that it is stale after corrections, or that the line moved, offering a new test', async () => {
    await done(wireLineTest(wireDone(), { stale: true }));
    expect(el().querySelector('.verdict-card .stale-note')!.textContent).toContain('Out of date');

    await done(wireLineTest(wireDone(), { moved: true, line_count: 128 }));
    const note = el().querySelector('.verdict-card .stale-note')!;
    expect(note.textContent).toContain('measured the top 64');
    expect(note.textContent).toContain('keeps the top 128 now');
    const again: number[] = [];
    fixture.componentInstance.testAgain.subscribe(() => again.push(1));
    (note.querySelector('button') as HTMLButtonElement).click();
    expect(again.length).toBe(1);
  });

  it('at Done, ↓ walks back to the last pick voted, ←/→ do nothing, and nothing reaches the list (#5502)', async () => {
    await done(wireLineTest(wireDone({ votes: wireVotes([3, 'good'], [9, 'bad']) })));
    const actions: KeyboardAction[] = [];
    keyboard.action$.subscribe((a) => actions.push(a));
    press('ArrowRight');
    expect(session.currentId()).toBeNull();
    press('ArrowDown');
    expect(session.currentId()).toBe(9);
    expect(session.currentVote()).toBe('bad');
    expect(actions).toEqual([]);
    httpMock.expectNone('/api/line-test/votes');
  });

  it('says there is nothing to test', async () => {
    session.load();
    httpMock.expectOne('/api/line-test').flush(wireLineTest(wireTest({ phase: 'nothing', picks: [] })));
    await settleZoneless(fixture);
    expect(el().querySelector('.stage-heading')!.textContent).toContain('Nothing to test');
  });
});
