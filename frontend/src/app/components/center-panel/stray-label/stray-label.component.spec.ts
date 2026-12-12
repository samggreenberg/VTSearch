import { ComponentFixture, TestBed } from '@angular/core/testing';

import { StrayLabel, StrayLabelComponent, StrayLabelVote } from './stray-label.component';
import { configureZoneless } from '../../../testing/zoneless-testbed';
import { settleZoneless } from '../../../testing/settle-resource';
import { provideHttpTesting } from '../../../testing/test-providers';

/**
 * The centre panel's view of a stored label whose item is not in the loaded
 * dataset (#5769): its thumbnail, a line saying why that is all it shows, and
 * a live vote row whose removal asks twice.
 */
describe('StrayLabelComponent', () => {
  let fixture: ComponentFixture<StrayLabelComponent>;
  let component: StrayLabelComponent;
  let votes: StrayLabelVote[];

  const label: StrayLabel = {
    id: 'e1',
    name: 'sunset.jpg',
    label: 'good',
    thumbnailUrl: '/api/detectors/Det/labels/e1/thumbnail',
    isAudio: false,
    fallbackIcon: '□',
    blurred: false,
  };

  async function show(value: StrayLabel): Promise<void> {
    fixture.componentRef.setInput('label', value);
    await settleZoneless(fixture);
  }

  const el = (): HTMLElement => fixture.nativeElement;
  const hint = (): HTMLElement | null => el().querySelector('.stray-confirm-hint');
  const button = (which: 'good' | 'bad'): HTMLButtonElement => el().querySelector(`.btn-${which}`)!;

  beforeEach(async () => {
    await configureZoneless({
      imports: [StrayLabelComponent],
      // The vote row's Toasty hint reads the user's settings.
      providers: [...provideHttpTesting()],
    }).compileComponents();
    fixture = TestBed.createComponent(StrayLabelComponent);
    component = fixture.componentInstance;
    votes = [];
    component.voted.subscribe((v) => votes.push(v));
    await show(label);
  });

  afterEach(() => fixture.destroy());

  it('shows the thumbnail, the name, and why that is all it shows', () => {
    const img = el().querySelector<HTMLImageElement>('img.stray-thumb');
    expect(img?.getAttribute('src')).toBe(label.thumbnailUrl);
    expect(el().querySelector('.stray-name')?.textContent).toContain('sunset.jpg');
    expect(el().querySelector('.stray-note')?.textContent).toContain("this item isn't in the current dataset");
  });

  it('lights the button of the label it carries', () => {
    expect(button('good').classList).toContain('voted');
    expect(button('bad').classList).not.toContain('voted');
  });

  it('shows the type icon when there is no thumbnail, or it fails to load', async () => {
    el().querySelector('img.stray-thumb')!.dispatchEvent(new Event('error'));
    await settleZoneless(fixture);
    expect(el().querySelector('img.stray-thumb')).toBeNull();
    expect(el().querySelector('.stray-icon')?.textContent).toContain('□');

    await show({ ...label, id: 'e2', thumbnailUrl: '', fallbackIcon: '¶' });
    expect(el().querySelector('.stray-icon')?.textContent).toContain('¶');
  });

  it('draws an audio label as its tinted waveform', async () => {
    await show({ ...label, isAudio: true });
    expect(el().querySelector('img.stray-thumb')).toBeNull();
    expect(el().querySelector('.stray-wave.waveform-mask')).not.toBeNull();
  });

  it('sends a flip at once: the label stays in a pile, so it is easy to take back', async () => {
    button('bad').click();
    await settleZoneless(fixture);
    expect(votes).toEqual([{ id: 'e1', vote: 'bad' }]);
    expect(hint()).toBeNull();
  });

  it('asks before a removal, and sends it on the second press', async () => {
    button('good').click();
    await settleZoneless(fixture);
    expect(votes).toEqual([]);
    expect(hint()?.textContent).toContain("once its label is removed it can't be labeled again from here");
    expect(hint()?.textContent).toContain('Press → (or Good) again');

    component.vote('good');
    await settleZoneless(fixture);
    expect(votes).toEqual([{ id: 'e1', vote: 'good' }]);
    expect(hint()).toBeNull();
  });

  it('names the Bad key for a Bad label', async () => {
    await show({ ...label, label: 'bad' });
    component.vote('bad');
    await settleZoneless(fixture);
    expect(hint()?.textContent).toContain('Press ← (or Bad) again');
  });

  it('keeps the label on Esc', async () => {
    component.vote('good');
    await settleZoneless(fixture);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    await settleZoneless(fixture);
    expect(hint()).toBeNull();

    // Disarmed: the next press asks again rather than removing.
    component.vote('good');
    await settleZoneless(fixture);
    expect(votes).toEqual([]);
    expect(hint()).not.toBeNull();
  });

  it('disarms when the other button is pressed, sending that flip instead', async () => {
    component.vote('good');
    component.vote('bad');
    await settleZoneless(fixture);
    expect(votes).toEqual([{ id: 'e1', vote: 'bad' }]);
    expect(hint()).toBeNull();
  });

  it('disarms when another label takes its place, but not when the poll hands back the same one', async () => {
    component.vote('good');
    await show({ ...label });
    expect(hint()).not.toBeNull();

    await show({ ...label, id: 'e2' });
    expect(hint()).toBeNull();
  });

  it('takes no vote while voting is blocked or the detector is read-only', async () => {
    fixture.componentRef.setInput('disabled', true);
    await settleZoneless(fixture);
    component.vote('bad');
    component.vote('good');
    fixture.componentRef.setInput('disabled', false);
    fixture.componentRef.setInput('readOnly', true);
    await settleZoneless(fixture);
    component.vote('bad');
    await settleZoneless(fixture);
    expect(votes).toEqual([]);
    expect(hint()).toBeNull();
    expect(button('good').disabled).toBe(true);
  });
});
