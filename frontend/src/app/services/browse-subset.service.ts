import { Injectable } from '@angular/core';
import type { AutoDetectDetectorResult, AutoDetectResultsData } from '../models/api.models';
import { splitAtNotch } from '../utils/results-notch';

/** Which of a Find run's rows the Find Results dialog lists, and so browses. */
export type RunBrowseSides = 'good' | 'bad' | 'both';

/**
 * Where a subset browse was launched from, and so where its **Back** returns:
 * the Tune view, or the Find Results dialog of run *runId* (#4615), which
 * reopens on the Dashboard. Rides the browse URL's query
 * (`from=results&run=…&sides=…`, and `notch=…` when the dialog listed another
 * notch of the Threshold than the run's, #5540) rather than the in-memory
 * handoff, so it survives a reload, and names enough for the browse view to
 * rebuild a run's map without the handoff (#5129). The one exception is
 * *detectors*, the names the top bar shows (#5734): they ride the handoff, and
 * a rebuild reads them off the run with the ids.
 */
export type BrowseSubsetOrigin =
  | { kind: 'test' }
  | { kind: 'results'; runId: string; sides: RunBrowseSides; notch?: number | null; detectors?: string[] };

/** The `/browse/:datasetId` query params that open a subset browse from *origin*. */
export function subsetBrowseQueryParams(origin: BrowseSubsetOrigin): Record<string, string | number> {
  if (origin.kind !== 'results') return { subset: 1 };
  const params: Record<string, string | number> = { subset: 1, from: 'results', run: origin.runId, sides: origin.sides };
  if (origin.notch != null) params['notch'] = origin.notch;
  return params;
}

/** The `sides` query param as a {@link RunBrowseSides}: Good, the dialog's
 *  default, when it is absent or unrecognised. */
export function runBrowseSidesParam(raw: string | null): RunBrowseSides {
  return raw === 'bad' || raw === 'both' ? raw : 'good';
}

/**
 * The media ids a Browse of *run*'s *sides* rows lays out, once each: a media
 * two detectors both called Good is one item on the map. *notch* splits each
 * detector at that notch of the Threshold rather than the run's own (#5540).
 * The Find Results dialog's Browse button and the browse view rebuilding that
 * map from a link both ask this, so they lay out the same set.
 */
export function runBrowseIds(run: AutoDetectResultsData, sides: RunBrowseSides, notch: number | null = null): number[] {
  const ids = new Set<number>();
  for (const result of Object.values(run.results || {})) {
    for (const id of listedIds(result, sides, notch)) ids.add(id);
  }
  return [...ids];
}

/**
 * The detectors whose rows that Browse lays out, by name, in the run's order:
 * what the top bar names while the map is on screen (#5734). A detector with
 * no row on *sides* puts nothing on the map, so it is left out.
 */
export function runBrowseDetectors(run: AutoDetectResultsData, sides: RunBrowseSides, notch: number | null = null): string[] {
  return Object.entries(run.results || {})
    .filter(([, result]) => listedIds(result, sides, notch).length > 0)
    .map(([key, result]) => result.detector_name || key);
}

/** The media ids of one detector's column that the dialog lists on *sides*. */
function listedIds(result: AutoDetectDetectorResult, sides: RunBrowseSides, notch: number | null): number[] {
  const split = splitAtNotch(result, notch);
  const rows = [...(sides === 'bad' ? [] : split.good), ...(sides === 'good' ? [] : split.bad)];
  return rows.map((hit) => hit.id).filter((id): id is number => typeof id === 'number');
}

/** A subset of media ids to browse as its own UMAP projection. */
export interface BrowseSubset {
  /** Dataset the ids belong to (guards against a stale handoff). */
  datasetId: string;
  /** Media ids to project (e.g. the positives of a Find run). */
  ids: number[];
  /** A Find run's map only: the detectors whose rows it lays out, by name,
   *  for the top bar (see {@link runBrowseDetectors}). */
  detectors?: string[];
}

/**
 * Carries the subset selection from the Tune view (or the Find Results dialog)
 * to the Browse view across a route navigation. The launcher stashes the ids
 * here and navigates to `/browse/:datasetId?subset=1`; the Browse view reads
 * them back on init.
 *
 * In-memory only: a hard reload of the browse page loses the handoff (the
 * subset projection is ephemeral and recomputed on demand anyway), and the
 * browse view shows a "re-run Find" message in that case.
 */
@Injectable({ providedIn: 'root' })
export class BrowseSubsetService {
  private pending: BrowseSubset | null = null;
  private returningToFind = false;

  set(subset: BrowseSubset): void {
    this.pending = subset;
  }

  /** Read and clear the pending subset (single-shot handoff). */
  take(): BrowseSubset | null {
    const s = this.pending;
    this.pending = null;
    return s;
  }

  /**
   * Flag the reverse handoff: the user clicked "Back to Find" from the browse
   * view after verifying a selection (Verified Good / Verified Bad). The Find
   * view consumes this on init to SKIP its automatic re-run of detector
   * scoring — which would otherwise re-promote the just-verified items with the
   * unchanged model — and instead just refresh the (already-updated) vote
   * lists. Single-shot, like {@link take}.
   */
  markReturningToFind(): void {
    this.returningToFind = true;
  }

  /** Read and clear the returning-to-Find flag (single-shot). */
  consumeReturningToFind(): boolean {
    const r = this.returningToFind;
    this.returningToFind = false;
    return r;
  }
}
