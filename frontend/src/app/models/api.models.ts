/* TypeScript interfaces matching the Flask API response shapes.
 *
 * Everything the backend describes in its OpenAPI schemas is re-exported
 * from `../generated/api-client` rather than mirrored by hand, so a backend
 * field rename breaks this build instead of silently reaching runtime.  What
 * remains hand-written below is exactly what the spec cannot describe:
 *
 * - **SSE payloads** (`ProgressEvent`, `LoadingTask`,
 *   `VotingIterationsResponse`) arrive over `/api/events`, a raw streaming
 *   `Response` that flask-smorest does not model.
 * - **Client-side shapes** (`PayloadVariant`, `AutoDetectResultsData`'s
 *   Find-mode fields) that no endpoint returns.
 * - **Request-side settings shapes** (`SourceSpec`, `ImportDefaults*`,
 *   `CleanerSelection`) the frontend builds and posts.
 */

import type { MediaIdsListResponse } from '../generated/api-client/models/media-ids-list-response';
import type { MediaBatchResponse } from '../generated/api-client/models/media-batch-response';
import type { AutoDetectResult } from '../generated/api-client/models/auto-detect-result';
import type { AutoFindExportStatus } from '../generated/api-client/models/auto-find-export-status';
import type { Hit } from '../generated/api-client/models/hit';

// Plugin-metadata and listing payloads, all described by nested Marshmallow
// schemas in `vtsearch/schemas/datasets/` and `vtsearch/schemas/eval.py`.
export type { EmbedderInfo } from '../generated/api-client/models/embedder-info';
export type { MediaTypeInfo } from '../generated/api-client/models/media-type-info';
export type { ConverterInfo } from '../generated/api-client/models/converter-info';
export type { ImporterInfo } from '../generated/api-client/models/importer-info';
export type { ImporterField } from '../generated/api-client/models/importer-field';
export type { ImporterPickerTab } from '../generated/api-client/models/importer-picker-tab';
export type { ClipperInfo } from '../generated/api-client/models/clipper-info';
export type { ClipperParameter } from '../generated/api-client/models/clipper-parameter';
export type { CleanerInfo } from '../generated/api-client/models/cleaner-info';
export type { DatasetRegistryEntry } from '../generated/api-client/models/dataset-registry-entry';
export type { DetectMediaTypeResponse } from '../generated/api-client/models/detect-media-type-response';
export type { FieldOptions } from '../generated/api-client/models/field-options';
export type { PluginFieldListingResponse } from '../generated/api-client/models/plugin-field-listing-response';
export type { SmartPoint } from '../generated/api-client/models/smart-point';
export type { StabilityPoint } from '../generated/api-client/models/stability-point';
export type { DiversityPoint } from '../generated/api-client/models/diversity-point';

// --- Medias ---

/**
 * The renderable media shape: a stub from ``GET /api/medias/ids``
 * (``id``, ``type``, optional ``embedder``) optionally augmented with the
 * full per-item metadata returned by ``POST /api/medias/batch``
 * (``filename``, ``md5``, ``custom_metadata``, clip extents, …).
 *
 * Derived directly from the two generated DTOs so backend schema changes
 * propagate without a hand-maintained mirror.  Components consume this
 * type wherever the data flow can deliver either a stub (initial listing,
 * cache miss) or a hydrated batch entry.
 */
export type Media = MediaIdsListResponse &
  Partial<Omit<MediaBatchResponse, keyof MediaIdsListResponse>>;

// --- Progress ---

/**
 * The unified shape every long-running operation emits over the SSE stream
 * (`/api/events`; see `progress-events.service.ts`).
 *
 * Backend: every singleton `ProgressTracker` (sort, eval, find) and
 * every per-task tracker created by `LoadingTasksTracker` carries the same
 * base fields plus the shared optional extras `step`/`total_steps`/`error`.
 * See `PROGRESS_COMMON_EXTRAS` in `vtscore/concurrency/progress_tracker.py`.
 *
 * Frontend: a single component/helper (`utils/format-progress.ts`) can render
 * any payload regardless of which operation produced it.
 */
export interface ProgressEvent {
  status?: string;
  message?: string;
  current?: number;
  total?: number;
  /** Sub-step counter for multi-phase operations (e.g. load→embed→stage). */
  step?: number | null;
  total_steps?: number | null;
  /** Error message if the operation failed. */
  error?: string | null;
  /**
   * Smoothed remaining-seconds estimate filled in by
   * ``ProgressTracker._compute_eta`` once the bar has been running long
   * enough (>5s) with a known total. ``null`` means "no estimate yet".
   */
  eta_seconds?: number | null;
  /**
   * Whole-job completion fraction (0..1) for multi-step operations, computed
   * by ``ProgressTracker._compute_overall``. When present, the progress bar
   * fills once across the entire job (download → load → embed → finalize)
   * instead of resetting at each phase. ``null`` for single-phase operations,
   * where consumers fall back to ``current``/``total``.
   */
  overall?: number | null;
  /**
   * Whole-job fraction (0..1) at which the current step's slice ends. Paired
   * with ``overall`` it brackets the job's true position while a count-less
   * step keeps ``overall`` parked at the slice floor; `progressBarState` turns
   * the span into a bounded shimmer zone (`pulseTo`). ``null`` whenever
   * ``overall`` is ``null``.
   */
  overall_step_end?: number | null;
  /** Dataset-only: payload returned by combine-datasets staging. */
  staging_result?: unknown;
  /**
   * Detector-only: terminal counts published by a labelset-media ingest task
   * (`{ingested, applied, unresolved, failed}`); see
   * `vtscore/datasets/ingest_task.py`. `null`/absent until the task finishes.
   */
  ingest_result?: unknown;
  [key: string]: unknown;
}

/**
 * A one-off message the backend wants shown to the user, delivered on the
 * `notification` channel of `/api/events` and rendered as a toast by
 * `ToastService`.
 *
 * Backend: `vtscore/concurrency/notifications.py`. Any server-side code —
 * most usefully a plugin that hit a recoverable problem and chose to carry
 * on — calls `notify(...)` and every connected client receives this shape.
 *
 * Unlike `ProgressEvent` this is an event, not a snapshot: it is broadcast
 * once, is never re-sent on a heartbeat, and is not replayed to a client that
 * connects afterwards.
 */
export interface ServerNotification {
  /** Unique per backend process; used as the toast's dedup key. */
  id: string;
  /** `error`/`warning` toasts stay until dismissed; the rest auto-dismiss. */
  level: 'info' | 'success' | 'warning' | 'error';
  message: string;
  detail?: string | null;
  /** Who spoke — usually a plugin's `display_name`. */
  source?: string | null;
  /** Unix seconds. */
  timestamp?: number;
  /**
   * The specific things the message is about (skipped files, dropped items),
   * one per entry. Shown behind the toast's Details toggle, with Copy List.
   */
  items?: string[] | null;
}

// --- Datasets ---

/**
 * A per-task progress event from the `loading-tasks` /
 * `detector-loading-tasks` SSE channels. Wraps `ProgressEvent` with the
 * task identity/metadata fields the dashboard needs to render one row per
 * concurrent load. The base fields are non-optional here because every task
 * tracker writes them through `ProgressTracker.update`.
 */
export interface LoadingTask extends ProgressEvent {
  status: string;
  message: string;
  current: number;
  total: number;
  task_id: string;
  name: string;
  created_at: number;
  dataset_id?: string;
  detector_id?: string;
  media_type?: string;
  embedder?: string;
  /** Present on a background AutoFind's row (task ids starting `_autofind_`). */
  autofind?: AutoFindTaskInfo;
  /** User the task runs for. A kept failure is only streamed to them (#4973). */
  created_by?: string;
  /** Set on imports: a failure stays on the channel until dismissed (#4973). */
  keep_failure?: boolean;
  /** What the task reads, as a person would name it (an import's origin). */
  source?: string;
  /** Epoch seconds the task finished at; absent while it runs. */
  finished_at?: number;
}

/** One row of a multi-media import specification.  See
 *  ``docs/EXTENDING-media.md``. */
export interface SourceSpec {
  source_type: string;
  /** ``null`` means "include directly" (source_type must equal output). */
  converter: string | null;
  params: Record<string, string | number | null>;
}

/** One cleaner's saved cleanup choice inside an import default. */
export interface SavedCleanerChoice {
  enabled: boolean;
  /** Parameter overrides; only present on an enabled cleaner that has any. */
  params?: Record<string, number | string>;
}

/** Saved per-mediaType defaults for the Add Dataset advanced panel:
 *  the embedder, clipper (+ params), converter rows, cleanup gates, ingest
 *  toggles and Multi-Dataset kinds the user wants applied automatically every
 *  time they import a dataset whose output is the matching mediaType. Edited
 *  from Settings > Import (all but the cleanup gates and the Multi-Dataset
 *  kinds, which only the post-import "Save as default" offer writes); silently
 *  auto-filled into the importer form on importer selection. */
export interface ImportDefaultsForMediaType {
  embedder?: string;
  clipper?: string;
  clipper_params?: Record<string, string | number>;
  /** Source-spec rows to seed into the importer's "Include media" picker.
   *  May omit the native "include directly" row; the importer adds it
   *  implicitly so the form is never empty. */
  source_specs?: SourceSpec[];
  /** Cleanup choice per cleaner name, covering every cleaner registered when
   *  the default was saved - the disabled ones too, so a gate the user turned
   *  off stays off rather than falling back to its ``default_enabled``.
   *  Absent when the saved selection was the registry's own. */
  cleaners?: Record<string, SavedCleanerChoice>;
  /** "Build Browse map now"; only present when on. */
  build_projection?: boolean;
  /** "Merge near-duplicates"; only present when on. */
  merge_near_duplicates?: boolean;
  /** Multi-Dataset: the kinds (category ``type_id``s, e.g. ``["image",
   *  "face"]``) to tick when an import of this type starts, which opens the
   *  dialog in Multi-Dataset mode.  Absent means the single-dataset form.  A
   *  Multi-Dataset import is filed under the type it started from: a demo's
   *  own type, or the folder / form importers' media type. */
  multi_dataset?: string[];
}
export type ImportDefaultsByMediaType = Record<string, ImportDefaultsForMediaType>;

// --- Cleaners ---

/** A cleaner the user enabled for an import, with its parameter overrides.
 *  Serialised as the `cleaners` field of every import request. */
export interface CleanerSelection {
  name: string;
  params: Record<string, number | string>;
}

/** Which payload of an item a detail viewer should show: the canonical
 *  (cleaned) one, or the pre-clean snapshot a cleaner left behind.  `''` means
 *  canonical and is dropped from the request, so an item with no snapshot is
 *  fetched exactly as it was before cleaners existed. */
export type PayloadVariant = '' | 'original';

// --- Eval / Progress Charts ---

export interface VotingIterationsResponse {
  progress: number;
  total: number;
  done: boolean;
  [key: string]: unknown;
}

// --- Auto-detect Results ---

export type { AutoFindExportStatus } from '../generated/api-client/models/auto-find-export-status';

/**
 * One row of the AutoFind results table: a scored `Hit` from an AutoFind run
 * (`GET /api/autofind/runs/<run_id>`, same shape as `POST /api/auto-detect`).
 * Every field is optional so the table tolerates a sparse hit, but the *names
 * and types* still come from the generated model, so a backend rename breaks
 * the template that renders the column.
 *
 * `label` is the exception: the modal stamps it client-side when showing the
 * good and bad sides in one list.
 */
export type AutoDetectHit = Partial<Hit> & {
  /** `'good'` / `'bad'`, set by the modal when both sides share one list. */
  label?: string;
};

/** One detector's column of results (see `AutoDetectHit`). */
export type AutoDetectDetectorResult = Partial<
  Omit<AutoDetectResult, 'hits' | 'negative_hits'>
> & {
  hits: AutoDetectHit[];
  negative_hits?: AutoDetectHit[];
};

/**
 * What the Find Results modal renders: one AutoFind run's results
 * (`GET /api/autofind/runs/<run_id>`), which is the `POST /api/auto-detect`
 * body plus the dataset it scored.
 */
export interface AutoDetectResultsData {
  media_type?: string;
  detectors_run?: number;
  results: Record<string, AutoDetectDetectorResult>;
  /** AutoFind list entries whose detector file no longer exists on disk. */
  missing_detectors?: string[];
  /** Auto-export outcome (only when a results exporter ran). */
  auto_export?: AutoFindExportStatus;
  /** The dataset the run scored. */
  dataset_id?: string;
  dataset_name?: string;
  /** The background run these results came from (`GET /api/autofind/runs/<run_id>`). */
  run_id?: string;
  /** The Find Results dialog's ticked columns, sent with an export (#5464). */
  selected_columns?: string[];
}

/**
 * The `autofind` block on a background AutoFind's `loading-tasks` row (see
 * `vtsearch/runtime/autofind.py`). The identity half is there from the
 * first frame; the counts arrive with the terminal (`idle`) frame of a run
 * that finished.
 */
export interface AutoFindTaskInfo {
  /** Same as the task id; what `GET /api/autofind/runs/<run_id>` answers to. */
  run_id: string;
  /** The user who started the run; only they can read its results. */
  owner: string;
  /** `import`: a finished web import started it. `manual`: the dataset ⋯
   *  menu's Run AutoFind did. `find`: the Dashboard's Find button did. */
  trigger: 'import' | 'manual' | 'find';
  dataset_id: string;
  dataset_name: string;
  detectors_run?: number;
  total_hits?: number;
  missing_detectors?: string[];
  auto_export?: AutoFindExportStatus | null;
  /** Set on an import's run that had nothing to run (the user's AutoFind
   *  detectors are for another media type, or need an embedder the dataset
   *  lacks): the reason. Such a row is idle from its first frame. */
  skipped?: string;
  /** The detectors whose training-domain check says this dataset looks
   *  unlike the one they were trained on (#5501), for the run's notice. */
  domain_shifts?: AutoFindDomainShift[];
}

/** One detector of {@link AutoFindTaskInfo.domain_shifts}. */
export interface AutoFindDomainShift {
  detector_name: string;
  reference_dataset_name: string;
  /** The share of the scored dataset atypical of the training dataset, 0-1. */
  frac_atypical: number;
  /** The warning's line, worded by the server as Tune words it. */
  message: string;
}
