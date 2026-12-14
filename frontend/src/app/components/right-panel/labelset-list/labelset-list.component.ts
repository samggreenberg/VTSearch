import { ChangeDetectionStrategy, Component, computed, inject, input, output } from '@angular/core';
import { CommonModule } from '@angular/common';
import type { DetectorLabelView } from '../../../generated/api-client/models/detector-label-view';
import { LabelSortMode } from '../label-sort/label-sort.component';
import { ActiveDatasetService } from '../../../services/active-dataset.service';
import { DetectorsLabelsApiService } from '../../../services/detectors-labels-api.service';
import { MediaTypeCapabilityService } from '../../../services/media-type-capability.service';
import { VoteGridComponent, VoteGridEntry } from '../vote-grid/vote-grid.component';
import { sortListEntries } from '../../../utils/sort-list-entries';
import { labelFallbackIcon, withRegionParam } from '../../../utils/label-tile';

interface SortedElement extends DetectorLabelView, VoteGridEntry {
  confidence: number;
}

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-labelset-list',
  standalone: true,
  imports: [CommonModule, VoteGridComponent],
  templateUrl: './labelset-list.component.html',
  styleUrls: ['../label-list/label-list.component.scss'],
})
export class LabelsetListComponent {
  private detectorsLabelsApi = inject(DetectorsLabelsApiService);
  private activeDataset = inject(ActiveDatasetService);
  private mediaTypeCaps = inject(MediaTypeCapabilityService);

  readonly label = input<'good' | 'bad'>('good');
  readonly elements = input<DetectorLabelView[]>([]);
  readonly modelName = input<string>('');
  readonly sortMode = input<LabelSortMode>('time-desc');
  readonly gridGoalWidth = input<number>(80);
  readonly focusMode = input<'click' | 'hover'>('click');
  readonly elementSelected = output<DetectorLabelView>();
  readonly elementVote = output<{
    id: string;
    vote: 'good' | 'bad';
}>();

  // Recomputes when any of the inputs it reads change (elements, label,
  // modelName, sortMode) or the active dataset does; signal inputs don't fire
  // ngOnChanges.
  readonly sortedEntries = computed<SortedElement[]>(() => this.buildSorted());

  private buildSorted(): SortedElement[] {
    // The dataset `cid` resolves into: the active one, which the server read.
    const datasetId = this.activeDataset.activeId();
    const entries: SortedElement[] = this.elements().map((e) => ({
      ...e,
      key: e.id,
      confidence: e.score >= 0 ? (this.label() === 'good' ? e.score : 1 - e.score) : -1,
      thumbnailUrl: this.buildThumbnailUrl(e),
      fallbackIcon: labelFallbackIcon(e.media_type),
      missing: e.cid === null || e.cid === undefined,
      // Audio waveforms are theme-agnostic alpha masks (issue #2369); flag them
      // so vote-grid tints them via a CSS mask instead of a plain <img>.
      isAudio: e.media_type === 'audio',
      // In the loaded dataset, `cid` is its media id there and its blur state
      // decides; outside it, the server applied the blur rules to the label's
      // own stored metadata.
      blurId: e.cid ?? null,
      blurDatasetId: datasetId,
      blurredFallback: e.blurred ?? false,
    }));
    return sortListEntries(entries, this.sortMode());
  }

  private buildThumbnailUrl(entry: DetectorLabelView): string {
    const modelName = this.modelName();
    if (!modelName || !this.mediaTypeCaps.usesThumbnails(entry.media_type)) return '';
    return withRegionParam(this.detectorsLabelsApi.labelThumbnailUrl(modelName, entry.id), entry.region_box);
  }

  onEntrySelected(entry: VoteGridEntry): void {
    this.elementSelected.emit(entry as SortedElement);
  }

  onEntryVote(event: { entry: VoteGridEntry; vote: 'good' | 'bad' }): void {
    this.elementVote.emit({ id: event.entry.key, vote: event.vote });
  }
}
