import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { map } from 'rxjs/operators';

import { ApiConfiguration } from '../generated/api-client/api-configuration';
import type { FieldOptions, PluginFieldListingResponse } from '../models/api.models';
import type { LabelImporterEntry } from '../generated/api-client/models/label-importer-entry';
import type { IngestMissingResponse } from '../generated/api-client/models/ingest-missing-response';
import type { LabelImporterSuggestedNameResponse } from '../generated/api-client/models/label-importer-suggested-name-response';
import { getLabelImporters } from '../generated/api-client/fn/label-importers/get-label-importers';
import { ingestMissing } from '../generated/api-client/fn/label-importers/ingest-missing';
import { labelImporterSuggestedName } from '../generated/api-client/fn/label-importers/label-importer-suggested-name';

@Injectable({ providedIn: 'root' })
export class LabelImportersApiService {
  private http = inject(HttpClient);
  private config = inject(ApiConfiguration);

  list(): Observable<LabelImporterEntry[]> {
    return getLabelImporters(this.http, this.config.rootUrl).pipe(map((r) => r.body));
  }

  /** Plugin-field route: request body shape is plugin-dependent and not
   *  described in the OpenAPI spec, so this stays on plain HttpClient (same
   *  pattern as ``SettingsIoApiService.runImport``). See "Routes absent
   *  from the spec" in docs/API.md. */
  runImport(importerName: string, params: Record<string, unknown>, file?: File, fileFieldKey?: string): Observable<unknown> {
    if (file && fileFieldKey) {
      const formData = new FormData();
      formData.append(fileFieldKey, file, file.name);
      for (const [key, value] of Object.entries(params)) {
        if (key !== fileFieldKey) {
          formData.append(key, String(value ?? ''));
        }
      }
      return this.http.post(`/api/label-importers/import/${encodeURIComponent(importerName)}`, formData);
    }
    return this.http.post(`/api/label-importers/import/${encodeURIComponent(importerName)}`, params);
  }

  /** Plugin-field route; see ``runImport`` above. */
  runModelImport(
    modelName: string,
    importerName: string,
    params: Record<string, unknown>,
    file?: File,
    fileFieldKey?: string,
  ): Observable<unknown> {
    const url = `/api/detectors/${encodeURIComponent(modelName)}/import-labels/${encodeURIComponent(importerName)}`;
    if (file && fileFieldKey) {
      const formData = new FormData();
      formData.append(fileFieldKey, file, file.name);
      for (const [key, value] of Object.entries(params)) {
        if (key !== fileFieldKey) {
          formData.append(key, String(value ?? ''));
        }
      }
      return this.http.post(url, formData);
    }
    return this.http.post(url, params);
  }

  getFieldOptions(importerName: string, fieldKey: string, values: Record<string, string>): Observable<{ options: FieldOptions[] }> {
    return this.http.post<{ options: FieldOptions[] }>(
      `/api/label-importers/field-options/${encodeURIComponent(importerName)}`,
      { field_key: fieldKey, values },
    );
  }

  /** One folder of a ``plugin_path`` field's tree: the importer's
   *  ``get_field_listing`` for *path* (``''`` is the root). */
  getFieldListing(
    importerName: string,
    fieldKey: string,
    path: string,
    values: Readonly<Record<string, unknown>>,
  ): Observable<PluginFieldListingResponse> {
    return this.http.post<PluginFieldListingResponse>(
      `/api/label-importers/field-listing/${encodeURIComponent(importerName)}`,
      { field_key: fieldKey, path, values },
    );
  }

  /**
   * Ask the label importer what it would name a detector created from
   * *values* (#5342).
   *
   * Backed by the plugin's ``default_detector_name``, so an importer can
   * turn an opaque selection (an id, a saved-query key) into a
   * human-readable name for the New Detector › Trained form's name box.
   */
  getSuggestedName(importerName: string, values: Record<string, unknown>): Observable<LabelImporterSuggestedNameResponse> {
    return labelImporterSuggestedName(this.http, this.config.rootUrl, {
      importer_name: importerName,
      body: { values },
    }).pipe(map((r) => r.body));
  }

  ingestMissing(entries: Record<string, unknown>[]): Observable<IngestMissingResponse> {
    return ingestMissing(this.http, this.config.rootUrl, {
      body: { entries },
    }).pipe(map((r) => r.body));
  }
}
