import { ComponentFixture, TestBed } from '@angular/core/testing';

import { DatasetCountsComponent } from './dataset-counts.component';
import { STOP_CAP_VOTES, TYPICAL_DONE_VOTES } from '../../../services/autopilot-state.service';
import { provideZoneless } from '../../../testing/zoneless-testbed';
import { settleZoneless } from '../../../testing/settle-resource';

/** The Train header's counts (#5772). */
describe('DatasetCountsComponent', () => {
  let fixture: ComponentFixture<DatasetCountsComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [DatasetCountsComponent],
      providers: [...provideZoneless()],
    }).compileComponents();
    fixture = TestBed.createComponent(DatasetCountsComponent);
  });

  async function render(inputs: Record<string, unknown>): Promise<void> {
    for (const [name, value] of Object.entries(inputs)) fixture.componentRef.setInput(name, value);
    await settleZoneless(fixture);
  }

  function text(selector: string): string | null {
    const el = fixture.nativeElement.querySelector(selector) as HTMLElement | null;
    return el ? el.textContent!.replace(/\s+/g, ' ').trim() : null;
  }

  it("says how many items the dataset holds, in the media type's own noun", async () => {
    await render({ itemCount: 1240, itemNoun: 'Image' });
    expect(text('.count-row--dataset dt')).toBe('Dataset');
    expect(text('.count-row--dataset dd')).toBe('1,240 images');
  });

  it('says one item in the singular', async () => {
    await render({ itemCount: 1, itemNoun: 'Video' });
    expect(text('.count-row--dataset dd')).toBe('1 video');
  });

  it('leaves the dataset row out while the dataset loads', async () => {
    await render({ itemCount: 0, itemNoun: 'Image', labelsetCount: 4 });
    expect(text('.count-row--dataset')).toBeNull();
  });

  it('says how many labels the labelset holds, and how many are from this dataset', async () => {
    await render({ itemCount: 240, itemNoun: 'Image', labelsetCount: 1120, datasetLabelCount: 30 });
    expect(text('.count-row--labelset dt')).toBe('Labelset');
    expect(text('.labelset-total')).toBe('1,120 labels');
    expect(text('.labelset-here')).toBe('30 from this dataset');
  });

  it('says one label in the singular', async () => {
    await render({ labelsetCount: 1, datasetLabelCount: 1 });
    expect(text('.labelset-total')).toBe('1 label');
  });

  it('counts a detector with no labels yet as zero, not as unknown', async () => {
    await render({ labelsetCount: 0, datasetLabelCount: 0 });
    expect(text('.labelset-total')).toBe('0 labels');
    expect(text('.labelset-here')).toBe('0 from this dataset');
  });

  it('leaves the labelset row out until the labelset has loaded', async () => {
    await render({ itemCount: 240, itemNoun: 'Image', labelsetCount: null, datasetLabelCount: 0 });
    expect(text('.count-row--labelset')).toBeNull();
  });

  it("keeps Autopilot's vote-counter tooltip on the from-this-dataset count (#5539)", async () => {
    await render({ labelsetCount: 12, datasetLabelCount: 12 });
    const here = fixture.nativeElement.querySelector('.labelset-here') as HTMLElement;
    expect(here.title).toBe(
      `Your votes on this dataset. Most detectors are trained within ${TYPICAL_DONE_VOTES} votes, `
        + `and Autopilot never asks for more than ${STOP_CAP_VOTES}.`,
    );
  });
});
