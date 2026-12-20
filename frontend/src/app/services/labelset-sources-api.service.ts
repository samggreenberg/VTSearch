import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { map } from 'rxjs/operators';

import { ApiConfiguration } from '../generated/api-client/api-configuration';
import type { DefaultLabelsetSource } from '../generated/api-client/models/default-labelset-source';
import type { DetectorLabelsetSource } from '../generated/api-client/models/detector-labelset-source';
import type { FieldOptions } from '../generated/api-client/models/field-options';
import type { LabelsetSourceEntry } from '../generated/api-client/models/labelset-source-entry';
import type { OkMessage } from '../generated/api-client/models/ok-message';
import type { PluginFieldListingResponse } from '../generated/api-client/models/plugin-field-listing-response';
import { getDefaultLabelsetSource } from '../generated/api-client/fn/sync-sources/get-default-labelset-source';
import { getDetectorLabelsetSource } from '../generated/api-client/fn/sync-sources/get-detector-labelset-source';
import { labelsetSourceFieldListing } from '../generated/api-client/fn/sync-sources/labelset-source-field-listing';
import { labelsetSourceFieldOptions } from '../generated/api-client/fn/sync-sources/labelset-source-field-options';
import { listLabelsetSourcesRoute } from '../generated/api-client/fn/sync-sources/list-labelset-sources-route';
import { setDetectorLabelsetSource } from '../generated/api-client/fn/sync-sources/set-detector-labelset-source';

/**
 * Where a detector's labels are kept current outside VTSearch (#4913).
 *
 * A *labelset source* is a sync target a detector's whole labelset is pushed
 * to as it changes. The deployment may name a default every detector follows
 * ({@link getDefault}); the admin fixes some of its field values and users
 * fill in the rest, which is what the New Detector form and the Dashboard's
 * "Auto-export…" action collect and {@link setDetectorSource} stores on the
 * detector.
 */
@Injectable({ providedIn: 'root' })
export class LabelsetSourcesApiService {
  private http = inject(HttpClient);
  private config = inject(ApiConfiguration);

  /** The deployment-wide source, with only the fields a user still fills in;
   *  `null` when the deployment has none. */
  getDefault(): Observable<DefaultLabelsetSource | null> {
    return getDefaultLabelsetSource(this.http, this.config.rootUrl).pipe(map((r) => r.body ?? null));
  }

  /** Every registered labelset source plugin, with all its fields and its
   *  capability flags (`supports_sync`, `supports_sharing`,
   *  `supports_recipient_search`). */
  listSources(): Observable<LabelsetSourceEntry[]> {
    return listLabelsetSourcesRoute(this.http, this.config.rootUrl).pipe(map((r) => r.body ?? []));
  }

  /** Current option list for one of *sourceName*'s ``dynamic_options``
   *  select fields, given a snapshot of the form's values. The server lays
   *  the deployment default's fixed values over that snapshot, since the
   *  form never holds them. */
  getFieldOptions(
    sourceName: string,
    fieldKey: string,
    values: Record<string, string>,
  ): Observable<{ options: FieldOptions[] }> {
    return labelsetSourceFieldOptions(this.http, this.config.rootUrl, {
      source_name: sourceName,
      body: { field_key: fieldKey, values },
    }).pipe(map((r) => ({ options: r.body.options ?? [] })));
  }

  /** One folder of *sourceName*'s ``plugin_path`` field's tree, with the
   *  fixed values laid over *values* as for {@link getFieldOptions}. */
  getFieldListing(
    sourceName: string,
    fieldKey: string,
    path: string,
    values: Readonly<Record<string, unknown>>,
  ): Observable<PluginFieldListingResponse> {
    return labelsetSourceFieldListing(this.http, this.config.rootUrl, {
      source_name: sourceName,
      body: { field_key: fieldKey, path, values: { ...values } },
    }).pipe(map((r) => r.body));
  }

  /** The source *detectorId* syncs with, or `null` when it syncs nowhere. */
  getDetectorSource(detectorId: string): Observable<DetectorLabelsetSource | null> {
    return getDetectorLabelsetSource(this.http, this.config.rootUrl, { detector_ref: detectorId }).pipe(
      map((r) => r.body ?? null),
    );
  }

  /** Link *detectorId* to *sourceName* with its own field values. The server
   *  validates them, then levels the detector with what the source already
   *  holds. */
  setDetectorSource(
    detectorId: string,
    sourceName: string,
    fieldValues: Record<string, string>,
  ): Observable<OkMessage> {
    return setDetectorLabelsetSource(this.http, this.config.rootUrl, {
      detector_ref: detectorId,
      body: { source_name: sourceName, field_values: fieldValues },
    }).pipe(map((r) => r.body));
  }
}
