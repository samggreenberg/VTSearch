import { signal } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { NavigationEnd, Router } from '@angular/router';
import { Observable, of, Subject, throwError } from 'rxjs';

import type { FindTrainingDomainResponse } from '../generated/api-client/models/find-training-domain-response';
import { ActiveContextService } from './active-context.service';
import { DatasetStateService } from './dataset-state.service';
import { DetectorsFindApiService } from './detectors-find-api.service';
import { ToastService } from './toast.service';
import { TrainingDomainAlertService } from './training-domain-alert.service';

function report(over: Partial<FindTrainingDomainResponse> & { shifted?: boolean; frac?: number } = {}): FindTrainingDomainResponse {
  const { shifted = true, frac = 0.31, ...rest } = over;
  return {
    reference_dataset_id: 'photos',
    reference_dataset_name: 'Photos',
    labels_total: 52,
    labels_in_reference: 40,
    labels_in_active: 0,
    reason: '',
    domain_shift: {
      reference_dataset_id: 'photos',
      n_items: 200,
      alpha: 0.05,
      frac_atypical: frac,
      expected_atypical: 0.05,
      z_score: 9,
      median_pvalue: 0.2,
      shifted,
    },
    ...rest,
  };
}

const NOTHING_TO_COMPARE = report({
  domain_shift: null as unknown as FindTrainingDomainResponse['domain_shift'],
  reason: 'Reference dataset has no coverage atlas; build it first',
});

describe('TrainingDomainAlertService (#4961)', () => {
  let toast: { warning: ReturnType<typeof vi.fn>; dismiss: ReturnType<typeof vi.fn> };
  let navigate: ReturnType<typeof vi.fn>;
  let url: string;
  let respond: () => Observable<FindTrainingDomainResponse>;
  let calls: number;
  let context: ActiveContextService;
  let events: Subject<unknown>;

  function start(): TrainingDomainAlertService {
    let nextId = 0;
    toast = { warning: vi.fn(() => ++nextId), dismiss: vi.fn() };
    events = new Subject<unknown>();
    navigate = vi.fn(() => Promise.resolve(true));
    url = '/dashboard';
    calls = 0;
    TestBed.configureTestingModule({
      providers: [
        TrainingDomainAlertService,
        ActiveContextService,
        { provide: ToastService, useValue: toast },
        {
          provide: Router,
          useValue: {
            navigate,
            events,
            get url() {
              return url;
            },
          },
        },
        {
          provide: DetectorsFindApiService,
          useValue: {
            getTrainingDomain: () => {
              calls++;
              return respond();
            },
          },
        },
        {
          provide: DatasetStateService,
          useValue: {
            detectorById: signal(new Map([['cats', { id: 'cats', name: 'Cats' }]])),
            datasetById: signal(new Map([['screens', { id: 'screens', name: 'Screenshots' }]])),
          },
        },
      ],
    });
    context = TestBed.inject(ActiveContextService);
    const service = TestBed.inject(TrainingDomainAlertService);
    service.start();
    return service;
  }

  afterEach(() => TestBed.resetTestingModule());

  it('warns when the detector meets a dataset unlike the one it learned from', () => {
    respond = () => of(report());
    start();
    context.setActivePair('screens', 'cats');

    expect(toast.warning).toHaveBeenCalledTimes(1);
    const opts = toast.warning.mock.calls[0][0];
    // The Tune result's line and verdict, nothing stronger.
    expect(opts.message).toBe('31% of this dataset looks atypical vs Photos: likely domain shift');
    // Its next step is the toast's own Tune it button (#5545).
    expect(opts.detail).toBe('"Cats" learned mostly from "Photos". Tune it to check its calls on "Screenshots".');
    expect(opts.action.label).toBe('Tune it');
    expect(opts.dedupKey).toBe('training-domain:screens::cats');

    opts.action.onClick();
    expect(navigate).toHaveBeenCalledWith(['/tune', 'screens', 'cats']);
  });

  it('says nothing for a dataset like the training one', () => {
    respond = () => of(report({ shifted: false, frac: 0.03 }));
    start();
    context.setActivePair('screens', 'cats');
    expect(calls).toBe(1);
    expect(toast.warning).not.toHaveBeenCalled();
  });

  it('says nothing when there is nothing to compare, or the check fails', () => {
    respond = () => of(NOTHING_TO_COMPARE);
    start();
    context.setActivePair('screens', 'cats');
    respond = () => throwError(() => new Error('offline'));
    context.setActivePair('other', 'cats');
    expect(calls).toBe(2);
    expect(toast.warning).not.toHaveBeenCalled();
  });

  it('waits for both halves of the pair', () => {
    respond = () => of(report());
    start();
    context.setActivePair('screens', '');
    context.setActivePair('', 'cats');
    expect(calls).toBe(0);
  });

  it('warns once per pair per session', () => {
    respond = () => of(report());
    start();
    context.setActivePair('screens', 'cats');
    respond = () => of(report({ shifted: false }));
    context.setActivePair('more-photos', 'cats');
    respond = () => of(report());
    context.setActivePair('screens', 'cats');
    expect(toast.warning).toHaveBeenCalledTimes(1);
    // An answered pair is not asked again.
    expect(calls).toBe(2);
  });

  it('asks again about a pair whose check could not run', () => {
    respond = () => of(NOTHING_TO_COMPARE);
    start();
    context.setActivePair('screens', 'cats');
    context.setActivePair('photos', 'cats');
    respond = () => of(report());
    context.setActivePair('screens', 'cats');
    expect(calls).toBe(3);
    expect(toast.warning).toHaveBeenCalledTimes(1);
  });

  it('drops the answer for a pair the user has already left', () => {
    const pending = new Subject<FindTrainingDomainResponse>();
    respond = () => pending;
    start();
    context.setActivePair('screens', 'cats');
    respond = () => of(report({ shifted: false }));
    context.setActivePair('photos', 'cats');
    pending.next(report());
    expect(toast.warning).not.toHaveBeenCalled();
  });

  it('offers no Tune button when the user is already tuning, and points at where to check instead', () => {
    respond = () => of(report());
    start();
    url = '/tune/screens/cats';
    context.setActivePair('screens', 'cats');
    const opts = toast.warning.mock.calls[0][0];
    expect(opts.action).toBeUndefined();
    expect(opts.detail).toBe('"Cats" learned mostly from "Photos". Check its calls on "Screenshots" here, on the Autopilot tab.');
  });

  describe('on Train (#5770)', () => {
    /** The router finishing a navigation to *to*, after the guard has made its pair active. */
    function arrive(to: string): void {
      url = to;
      events.next(new NavigationEnd(1, to, to));
    }

    it('says nothing: the labels being added there are the fix', () => {
      respond = () => of(report());
      start();
      url = '/label/screens/cats';
      context.setActivePair('screens', 'cats');
      expect(calls).toBe(1);
      expect(toast.warning).not.toHaveBeenCalled();
    });

    it('leaves the pair unanswered, so it is asked again when it becomes active elsewhere', () => {
      respond = () => of(report());
      start();
      url = '/label/screens/cats';
      context.setActivePair('screens', 'cats');
      url = '/dashboard';
      respond = () => of(report({ shifted: false }));
      context.setActivePair('photos', 'cats');
      respond = () => of(report());
      context.setActivePair('screens', 'cats');
      expect(calls).toBe(3);
      expect(toast.warning).toHaveBeenCalledTimes(1);
      expect(toast.warning.mock.calls[0][0].action.label).toBe('Tune it');
    });

    it('takes down the warning already up for the pair it opens on', () => {
      respond = () => of(report());
      start();
      context.setActivePair('screens', 'cats');
      const id = toast.warning.mock.results[0].value;
      arrive('/label/screens/cats');
      expect(toast.dismiss).toHaveBeenCalledExactlyOnceWith(id);
      // Gone for good: coming back to Train does not reach for it again.
      arrive('/dashboard');
      arrive('/label/screens/cats');
      expect(toast.dismiss).toHaveBeenCalledTimes(1);
    });

    it("leaves another pair's warning up", () => {
      respond = () => of(report());
      start();
      context.setActivePair('screens', 'cats');
      respond = () => of(report({ shifted: false }));
      context.setActivePair('photos', 'cats');
      arrive('/label/photos/cats');
      expect(toast.dismiss).not.toHaveBeenCalled();
    });

    it('leaves the warning up when the user goes to Tune instead', () => {
      respond = () => of(report());
      start();
      context.setActivePair('screens', 'cats');
      arrive('/tune/screens/cats');
      expect(toast.dismiss).not.toHaveBeenCalled();
    });
  });
});
