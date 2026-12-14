import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { map } from 'rxjs/operators';

import { ApiConfiguration } from '../generated/api-client/api-configuration';
import type { DetectorLabelVoteResponse } from '../generated/api-client/models/detector-label-vote-response';
import type { DetectorLabelsDetailResponse } from '../generated/api-client/models/detector-labels-detail-response';
import type { DetectorSaveLabelsResponse } from '../generated/api-client/models/detector-save-labels-response';
import { getDetectorLabelsDetail } from '../generated/api-client/fn/detectors-labels/get-detector-labels-detail';
import { saveDetectorLabels } from '../generated/api-client/fn/detectors-labels/save-detector-labels';
import { voteDetectorLabel } from '../generated/api-client/fn/detectors-labels/vote-detector-label';
import { ActiveContextService } from './active-context.service';

/** A detector's saved labels: save / detail / vote / preview / thumbnail.
 *  Creating, combining, renaming and deleting a detector go through
 *  {@link DetectorsRegistryApiService}. */
@Injectable({ providedIn: 'root' })
export class DetectorsLabelsApiService {
  private http = inject(HttpClient);
  private config = inject(ApiConfiguration);
  private activeContext = inject(ActiveContextService);

  saveLabels(name: string): Observable<DetectorSaveLabelsResponse> {
    return saveDetectorLabels(this.http, this.config.rootUrl, { name }).pipe(
      map((r) => r.body),
    );
  }

  getLabelsDetail(name: string): Observable<DetectorLabelsDetailResponse> {
    return getDetectorLabelsDetail(this.http, this.config.rootUrl, { name }).pipe(
      map((r) => r.body),
    );
  }

  voteLabelElement(
    name: string,
    elementId: string,
    target: 'good' | 'bad' | 'remove',
  ): Observable<DetectorLabelVoteResponse> {
    return voteDetectorLabel(this.http, this.config.rootUrl, {
      name,
      element_id: elementId,
      body: { target },
    }).pipe(map((r) => r.body));
  }

  /** Preview/thumbnail URLs are binary streams; kept as direct URLs so the
   *  active-context query params reach the backend (the generated function
   *  for these declares the success body as ``Error`` because the spec only
   *  carries error responses). */
  labelPreviewUrl(name: string, elementId: string): string {
    return this.activeContext.mediaUrl(
      `/api/detectors/${encodeURIComponent(name)}/labels/${encodeURIComponent(elementId)}/preview`,
    );
  }

  labelThumbnailUrl(name: string, elementId: string): string {
    return this.activeContext.mediaUrl(
      `/api/detectors/${encodeURIComponent(name)}/labels/${encodeURIComponent(elementId)}/thumbnail`,
    );
  }
}
