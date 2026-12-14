import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Subject } from 'rxjs';

import { CombineDetectorsModalComponent } from './combine-detectors-modal.component';
import { DetectorsRegistryApiService } from '../../../services/detectors-registry-api.service';
import type { DetectorRegistryCombineResponse } from '../../../generated/api-client/models/detector-registry-combine-response';
import { DetectorRegistryEntry } from '../../../generated/api-client/models/detector-registry-entry';
import { configureZoneless } from '../../../testing/zoneless-testbed';
import { settleZoneless } from '../../../testing/settle-resource';

describe('CombineDetectorsModalComponent', () => {
  let component: CombineDetectorsModalComponent;
  let fixture: ComponentFixture<CombineDetectorsModalComponent>;
  /** Controllable stand-in for the combine request. */
  let combine$: Subject<DetectorRegistryCombineResponse>;
  /** The source ids each combine request named. */
  let combinedIds: string[][];

  const source = (id: string, name: string, numTraining: number): DetectorRegistryEntry =>
    ({ id, name, num_training: numTraining, media_type: 'audio' }) as DetectorRegistryEntry;

  beforeEach(async () => {
    combine$ = new Subject<DetectorRegistryCombineResponse>();
    combinedIds = [];

    await configureZoneless({
      imports: [CombineDetectorsModalComponent],
      providers: [
        {
          provide: DetectorsRegistryApiService,
          useValue: {
            combine: (ids: string[]) => {
              combinedIds.push(ids);
              return combine$.asObservable();
            },
          },
        },
      ],
    }).compileComponents();

    fixture = TestBed.createComponent(CombineDetectorsModalComponent);
    component = fixture.componentInstance;
    fixture.componentRef.setInput('sources', [source('id-barks', 'Barks', 3), source('id-yips', 'Yips', 5)]);
    fixture.componentRef.setInput('existingNames', ['Barks', 'Yips']);
  });

  const nameInput = () =>
    fixture.nativeElement.querySelector('#combine-new-name') as HTMLInputElement;
  const combineBtn = () =>
    fixture.nativeElement.querySelector('.btn--primary') as HTMLButtonElement;
  const cancelBtn = () =>
    fixture.nativeElement.querySelector('.btn--secondary') as HTMLButtonElement;
  const errorText = () => fixture.nativeElement.querySelector('.error-text') as HTMLElement | null;

  /** Type a name through ngModel and press Combine. */
  async function submitAs(name: string): Promise<void> {
    const el = nameInput();
    el.value = name;
    el.dispatchEvent(new Event('input'));
    await settleZoneless(fixture);
    combineBtn().click();
    await settleZoneless(fixture);
  }

  it('summarises the selected sources', async () => {
    await fixture.whenStable();
    const text = fixture.nativeElement.textContent as string;
    expect(text).toContain('Barks');
    expect(text).toContain('Yips');
    expect(text).toContain('2 detectors · 8 total labels');
  });

  it('names the sources\' media type on a server open to every type', async () => {
    await fixture.whenStable();
    expect(fixture.nativeElement.querySelector('.info-text')?.textContent).toContain('media type: Audio');
  });

  it('leaves it out on a server locked to that type, where it could be nothing else (#5106)', async () => {
    fixture.componentRef.setInput('soloMediaType', 'audio');
    await fixture.whenStable();
    const info = fixture.nativeElement.querySelector('.info-text')?.textContent as string;
    expect(info).not.toContain('media type');
    expect(info).toContain('2 detectors · 8 total labels');
  });

  it('blocks a name that collides with an existing detector', async () => {
    await fixture.whenStable();
    await submitAs('Barks');

    expect(errorText()?.textContent).toContain('already exists');
    expect(combineBtn().disabled).toBe(true);
    expect(combineBtn().title).toBe('A detector named "Barks" already exists.');
  });

  // #5533: a disabled Combine names the step still owed on hover.
  it('says the name is required while it is blank, and describes the action once it is typed', async () => {
    await fixture.whenStable();
    expect(combineBtn().disabled).toBe(true);
    expect(combineBtn().title).toBe('New name is required');

    const el = nameInput();
    el.value = 'All Dog Sounds';
    el.dispatchEvent(new Event('input'));
    await settleZoneless(fixture);
    expect(combineBtn().disabled).toBe(false);
    expect(combineBtn().title).toBe('Combine the selected detectors into a new one');
  });

  it('disables both buttons while the combine is in flight', async () => {
    await fixture.whenStable();
    await submitAs('All Dog Sounds');

    expect(combineBtn().textContent).toContain('Combining…');
    expect(combineBtn().disabled).toBe(true);
    expect(cancelBtn().disabled).toBe(true);
    expect(cancelBtn().title).toBe('Wait for the combine to finish');
  });

  // Zoneless staleness canary: the failure state is written from the combine
  // subscribe's error callback, and the success-only `created` output is the
  // component's sole other CD trigger. With plain fields the modal stayed on
  // "Combining…" with both buttons disabled and the server's message hidden
  // until an unrelated in-modal event happened to mark the view dirty.
  it('surfaces a rejected combine and re-enables the buttons (zoneless canary)', async () => {
    await fixture.whenStable();
    await submitAs('All Dog Sounds');

    combine$.error({ status: 409, error: { message: 'Name taken on disk.' } });
    await settleZoneless(fixture);

    expect(errorText()?.textContent).toContain('Name taken on disk.');
    expect(combineBtn().textContent).toContain('Combine');
    expect(combineBtn().disabled).toBe(false);
    expect(cancelBtn().disabled).toBe(false);
  });

  it('falls back to a status-specific message when the server sends no body', async () => {
    await fixture.whenStable();
    await submitAs('All Dog Sounds');

    combine$.error({ status: 422 });
    await settleZoneless(fixture);

    expect(errorText()?.textContent).toContain('Every label was a conflict');
  });

  it('names the sources by registry id, and emits the created name on success', async () => {
    await fixture.whenStable();
    let created = '';
    component.created.subscribe((n) => (created = n));
    await submitAs('All Dog Sounds');

    expect(combinedIds).toEqual([['id-barks', 'id-yips']]);
    combine$.next({ ok: true, detector: { name: 'All Dog Sounds' } } as DetectorRegistryCombineResponse);
    await settleZoneless(fixture);

    expect(created).toBe('All Dog Sounds');
    expect(component.submitting()).toBe(false);
  });
});
