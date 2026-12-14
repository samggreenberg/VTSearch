import { DestroyRef, Injectable, inject } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { NavigationEnd, Router } from '@angular/router';
import { EMPTY } from 'rxjs';
import { catchError, filter, map, switchMap } from 'rxjs/operators';

import type { FindTrainingDomainResponse } from '../generated/api-client/models/find-training-domain-response';
import { ActiveContextService } from './active-context.service';
import { DatasetStateService } from './dataset-state.service';
import { DetectorsFindApiService } from './detectors-find-api.service';
import { ToastService } from './toast.service';
import { domainShiftWarning } from '../utils/training-domain';

/** The active pair a check was run for. */
interface Pair {
  datasetId: string;
  modelId: string;
}

/**
 * Warn when a detector meets a dataset unlike the one it was trained on, before
 * the user runs it there (#4961).
 *
 * The Tune result's **Training-domain overlap** check used to be the only word
 * on this, and it shows only once a test is done. The check itself needs no
 * scored run, so this service runs it the moment a (dataset, detector) pair
 * becomes active: `GET /api/find/training-domain` works out the training
 * dataset (the loaded one holding most of the detector's labelled examples)
 * and reports how much of the active dataset looks unlike it. A
 * *likely domain shift* verdict raises a warning toast; anything else, and any
 * failure, says nothing.
 *
 * Train says nothing either (#5770). Every label added there is an example
 * from this dataset, which is the remedy the warning would ask for, so a
 * warning there would only nag the user about the fix they are making. A
 * check that answers while Train is open is dropped without counting as the
 * pair's answer, and opening Train takes down a warning already up for its pair.
 *
 * One toast per pair per session. A pair whose check could not run (the
 * training dataset not loaded yet, say), or answered on Train, is asked again
 * the next time it becomes active.
 */
@Injectable({ providedIn: 'root' })
export class TrainingDomainAlertService {
  private readonly activeContext = inject(ActiveContextService);
  private readonly datasetState = inject(DatasetStateService);
  private readonly findApi = inject(DetectorsFindApiService);
  private readonly toast = inject(ToastService);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);

  /** Pairs (`<datasetId>::<detectorId>`) whose check has given its answer this session. */
  private readonly answered = new Set<string>();
  /** The warning toast raised for each pair, by its id, so Train can take it down. */
  private readonly raised = new Map<string, number>();
  private started = false;

  /** Start watching the active pair. Safe to call more than once. */
  start(): void {
    if (this.started) return;
    this.started = true;
    this.activeContext.pair$
      .pipe(
        filter((pair) => !!pair.datasetId && !!pair.modelId && !this.answered.has(pairKey(pair))),
        // A newer pair supersedes the check still running for the last one.
        switchMap((pair) =>
          this.findApi.getTrainingDomain().pipe(
            map((report) => ({ pair, report })),
            catchError(() => EMPTY),
          ),
        ),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe(({ pair, report }) => this.onReport(pair, report));

    // The route guard has made Train's pair active by the time its navigation
    // ends, so the active pair is the one Train opened on.
    this.router.events
      .pipe(
        filter((e): e is NavigationEnd => e instanceof NavigationEnd && onTrain(e.urlAfterRedirects)),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe(() =>
        this.withdraw(pairKey({ datasetId: this.activeContext.datasetId, modelId: this.activeContext.modelId })),
      );
  }

  private onReport(pair: Pair, report: FindTrainingDomainResponse): void {
    const shift = report.domain_shift;
    if (!shift) return;
    const url = this.router.url;
    if (onTrain(url)) return;
    const key = pairKey(pair);
    this.answered.add(key);

    const detector = this.datasetState.detectorById().get(pair.modelId)?.name;
    const dataset = this.datasetState.datasetById().get(pair.datasetId)?.name;
    const onTune = url.split('?')[0].startsWith('/tune/');
    // The Tune result's own line, word for word, as Find Results and a run's
    // notice word it too (#5501); its next step points at the Tune it button,
    // or on Tune at where the calls get checked (#5545).
    const warning = domainShiftWarning(report, detector, dataset, onTune ? 'tune' : 'toast');
    if (!warning) return;
    const id = this.toast.warning({
      ...warning,
      action: onTune
        ? undefined
        : {
            label: 'Tune it',
            title: `Tune ${detector ?? 'this detector'} on ${dataset ?? 'this dataset'}`,
            onClick: () => void this.router.navigate(['/tune', pair.datasetId, pair.modelId]),
          },
      dedupKey: `training-domain:${key}`,
    });
    this.raised.set(key, id);
  }

  /** Take down the warning raised for the pair *key*, if it is still up. */
  private withdraw(key: string): void {
    const id = this.raised.get(key);
    if (id === undefined) return;
    this.raised.delete(key);
    this.toast.dismiss(id);
  }
}

function pairKey(pair: Pair): string {
  return `${pair.datasetId}::${pair.modelId}`;
}

/** Whether *url* is the Train view, which the router still calls `/label`. */
function onTrain(url: string): boolean {
  return url.split('?')[0].startsWith('/label/');
}
