import { DestroyRef, Injectable, signal } from '@angular/core';

/**
 * What one half of the top bar (a `vt-context-pulldown`) shows on a view that
 * fixes it to something other than the active pick (#5734).
 *
 * - `none`: the view uses no detector (or no dataset), so the half reads
 *   "N/A". The active pick still exists, but naming it would imply it matters
 *   here, and its placeholder would tell the user to go pick one.
 * - `ids`: the view shows these registry entries, named as an active pick is.
 * - `label`: fixed text, for what the registry can't name: a Find run's
 *   detectors (the run records them by name only), a detector's positives.
 *
 * `why` is the half's tooltip.
 */
export type ContextBarPin =
  | { kind: 'none'; why: string }
  | { kind: 'ids'; ids: string[]; why: string }
  | { kind: 'label'; label: string; why: string };

/** A view's pins, by half. A half left out shows the active pick. */
export interface ContextBarPins {
  dataset?: ContextBarPin;
  detector?: ContextBarPin;
}

/**
 * The views' say in the top bar. Each pulldown shows the active pair by
 * default (or, on the Dashboard, the tables' selection). A view where that
 * would mislead pins the half to what it actually shows: plain Browse and
 * People ignore the detector, a detector's positives use no dataset, and a
 * Find run's results are its own detectors', whichever one is active. A
 * pinned half is display-only, as the Browse and Tune views' halves are.
 */
@Injectable({ providedIn: 'root' })
export class ContextBarService {
  private readonly _pins = signal<ContextBarPins>({});
  readonly pins = this._pins.asReadonly();

  /**
   * Pin the halves named in *pins* for the life of the view that owns
   * *destroyRef*. A later call replaces every pin, so a view can refine them
   * as it learns more (a Find run's detectors arrive with the run). The
   * teardown only clears pins that are still this call's, so a view that
   * starts before the last one is torn down keeps its own.
   */
  pin(pins: ContextBarPins, destroyRef: DestroyRef): void {
    this._pins.set(pins);
    destroyRef.onDestroy(() => {
      if (this._pins() === pins) this._pins.set({});
    });
  }
}
