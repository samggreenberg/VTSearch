import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';
import { DecimalPipe } from '@angular/common';

import { VOTE_COUNT_TITLE } from '../../../services/autopilot-state.service';

/** "1 label", "120 labels": the count's noun, singular for exactly one. */
function counted(n: number, singular: string): string {
  return n === 1 ? singular : `${singular}s`;
}

/**
 * The Train view's dataset metadata (#5772), under the dataset's name at the
 * head of the left panel, so it shows on the Manual and Autopilot tabs alike:
 *
 * - **Dataset:** how many items the active dataset holds.
 * - **Labelset:** how many labels the active detector's labelset holds, from
 *   every dataset it has been trained on, and how many of them are this
 *   dataset's (the votes cast here). That second number was Autopilot's vote
 *   counter (#5539) and keeps its tooltip.
 *
 * Presentational only: the left panel hands it numbers it already holds.
 */
@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-dataset-counts',
  standalone: true,
  imports: [DecimalPipe],
  templateUrl: './dataset-counts.component.html',
  styleUrl: './dataset-counts.component.scss',
})
export class DatasetCountsComponent {
  /** Items in the active dataset; `0` while it loads (the row waits for it). */
  readonly itemCount = input(0);
  /** The media type's display name ("Image", "Audio"), singular. */
  readonly itemNoun = input('Item');
  /**
   * Labels in the active detector's labelset, across every dataset, or `null`
   * until `/api/votes` has answered: before then it is a zeroed default, not a
   * fact, and the row waits for it.
   */
  readonly labelsetCount = input<number | null>(null);
  /** Labels from this dataset: every Good and Bad vote cast on it. */
  readonly datasetLabelCount = input(0);

  readonly itemWord = computed(() => counted(this.itemCount(), this.itemNoun().toLowerCase()));
  readonly labelWord = computed(() => counted(this.labelsetCount() ?? 0, 'label'));

  readonly datasetLabelTitle = VOTE_COUNT_TITLE;
}
