import { TestBed } from '@angular/core/testing';
import { Observable, Subject, of } from 'rxjs';
import { LabelsetStateService } from './labelset-state.service';
import { DetectorsLabelsApiService } from './detectors-labels-api.service';
import type { DetectorLabelView } from '../generated/api-client/models/detector-label-view';
import type { DetectorLabelsDetailResponse } from '../generated/api-client/models/detector-labels-detail-response';

describe('LabelsetStateService', () => {
  let service: LabelsetStateService;
  let getLabelsDetail: ReturnType<typeof vi.fn>;
  let voteLabelElement: ReturnType<typeof vi.fn>;
  let response: DetectorLabelsDetailResponse;

  function view(id: string, label: 'good' | 'bad'): DetectorLabelView {
    return { id, label } as DetectorLabelView;
  }

  beforeEach(() => {
    response = { good: [], bad: [], media_type: '' } as DetectorLabelsDetailResponse;
    getLabelsDetail = vi.fn((): Observable<DetectorLabelsDetailResponse> => of(response));
    // Resolves synchronously by default; some tests swap in a pending Subject.
    voteLabelElement = vi.fn((): Observable<unknown> => of({}));
    TestBed.configureTestingModule({
      providers: [
        LabelsetStateService,
        { provide: DetectorsLabelsApiService, useValue: { getLabelsDetail, voteLabelElement } },
      ],
    });
    service = TestBed.inject(LabelsetStateService);
  });

  it('starts empty', () => {
    expect(service.good).toEqual([]);
    expect(service.bad).toEqual([]);
  });

  it('setModel(name) fetches and populates good / bad / media type', () => {
    response = { good: [view('a', 'good')], bad: [view('b', 'bad')], media_type: 'audio' };
    service.setModel('m1');
    expect(getLabelsDetail).toHaveBeenCalledWith('m1');
    expect(service.good).toEqual([view('a', 'good')]);
    expect(service.bad).toEqual([view('b', 'bad')]);
  });

  it('setModel(null) clears the labelset without fetching', () => {
    response = { good: [view('a', 'good')], bad: [], media_type: 'audio' };
    service.setModel('m1');
    getLabelsDetail.mockClear();

    service.setModel(null);
    expect(service.good).toEqual([]);
    expect(service.bad).toEqual([]);
    expect(getLabelsDetail).not.toHaveBeenCalled();
  });

  it('setting the same model twice does not refetch', () => {
    service.setModel('m1');
    getLabelsDetail.mockClear();
    service.setModel('m1');
    expect(getLabelsDetail).not.toHaveBeenCalled();
  });

  it('vote is a no-op when no model is set', () => {
    service.vote('a', 'good');
    expect(voteLabelElement).not.toHaveBeenCalled();
  });

  it('re-voting an element in its current direction sends target "remove"', () => {
    response = { good: [view('a', 'good')], bad: [], media_type: 'audio' };
    service.setModel('m1');
    // Pending vote so the follow-up refresh does not overwrite optimistic state.
    voteLabelElement.mockReturnValueOnce(new Subject<unknown>());

    service.vote('a', 'good');
    expect(voteLabelElement).toHaveBeenCalledWith('m1', 'a', 'remove');
    // Optimistically removed from both lists.
    expect(service.good).toEqual([]);
    expect(service.bad).toEqual([]);
  });

  it('voting the opposite direction flips the element and sends the clicked target', () => {
    response = { good: [view('a', 'good')], bad: [], media_type: 'audio' };
    service.setModel('m1');
    voteLabelElement.mockReturnValueOnce(new Subject<unknown>());

    service.vote('a', 'bad');
    expect(voteLabelElement).toHaveBeenCalledWith('m1', 'a', 'bad');
    expect(service.good).toEqual([]);
    expect(service.bad).toEqual([{ id: 'a', label: 'bad' }]);
  });

  it('a successful vote triggers a refresh', () => {
    service.setModel('m1');
    getLabelsDetail.mockClear();
    response = { good: [view('a', 'good')], bad: [], media_type: 'audio' };

    service.vote('a', 'good');
    // voteLabelElement resolves synchronously (of({})) → refresh runs.
    expect(getLabelsDetail).toHaveBeenCalledWith('m1');
  });

  it('startPolling fetches on an interval; stopPolling halts it', async () => {
    vi.useFakeTimers();
    try {
      service.setModel('m1');
      getLabelsDetail.mockClear();

      service.startPolling(1500);
      await vi.advanceTimersByTimeAsync(0);
      expect(getLabelsDetail).toHaveBeenCalledTimes(1);

      await vi.advanceTimersByTimeAsync(1500);
      expect(getLabelsDetail).toHaveBeenCalledTimes(2);

      service.stopPolling();
      await vi.advanceTimersByTimeAsync(3000);
      expect(getLabelsDetail).toHaveBeenCalledTimes(2);
    } finally {
      vi.useRealTimers();
    }
  });

  it('startPolling is idempotent while already polling', async () => {
    vi.useFakeTimers();
    try {
      service.setModel('m1');
      getLabelsDetail.mockClear();

      service.startPolling(1500);
      service.startPolling(1500);
      await vi.advanceTimersByTimeAsync(0);
      // A second loop would have doubled the fetches.
      expect(getLabelsDetail).toHaveBeenCalledTimes(1);
      service.stopPolling();
    } finally {
      vi.useRealTimers();
    }
  });

  describe('out-of-order labels-detail reads', () => {
    // A poll GET is in flight, the user flips 'a' from Good to Bad, and the
    // post-vote refresh() issues a second GET. Each read resolves on its own
    // Subject so the test picks the order.
    let pollRead: Subject<DetectorLabelsDetailResponse>;
    let refreshRead: Subject<DetectorLabelsDetailResponse>;
    const before = { good: [view('a', 'good')], bad: [], media_type: 'audio' };
    const after = { good: [], bad: [view('a', 'bad')], media_type: 'audio' };

    function resolve(read: Subject<DetectorLabelsDetailResponse>, resp: DetectorLabelsDetailResponse): void {
      read.next(resp);
      read.complete();
    }

    async function startPollThenVote(): Promise<void> {
      response = before;
      service.setModel('m1');
      pollRead = new Subject<DetectorLabelsDetailResponse>();
      refreshRead = new Subject<DetectorLabelsDetailResponse>();
      getLabelsDetail.mockClear();
      getLabelsDetail.mockReturnValueOnce(pollRead).mockReturnValueOnce(refreshRead);

      service.startPolling(1500);
      await vi.advanceTimersByTimeAsync(0);
      // The vote POST resolves synchronously, so refresh() runs right away.
      service.vote('a', 'bad');
      expect(getLabelsDetail).toHaveBeenCalledTimes(2);
    }

    beforeEach(() => {
      vi.useFakeTimers();
    });

    afterEach(() => {
      service.stopPolling();
      vi.useRealTimers();
    });

    it('drops an older poll read that resolves after the newer refresh()', async () => {
      await startPollThenVote();

      resolve(refreshRead, after);
      expect(service.good).toEqual([]);
      expect(service.bad).toEqual([view('a', 'bad')]);

      // The poll read the server before the vote committed; applying it would
      // snap 'a' back into Good.
      resolve(pollRead, before);
      expect(service.good).toEqual([]);
      expect(service.bad).toEqual([view('a', 'bad')]);
    });

    it('applies both reads when they resolve in order', async () => {
      await startPollThenVote();

      resolve(pollRead, before);
      expect(service.good).toEqual([view('a', 'good')]);
      expect(service.bad).toEqual([]);

      resolve(refreshRead, after);
      expect(service.good).toEqual([]);
      expect(service.bad).toEqual([view('a', 'bad')]);
    });
  });

  it('a fetch error leaves the current labelset intact', () => {
    response = { good: [view('a', 'good')], bad: [], media_type: 'audio' };
    service.setModel('m1');
    getLabelsDetail.mockReturnValueOnce(
      new Observable<DetectorLabelsDetailResponse>((o) => o.error(new Error('500'))),
    );

    service.refresh();
    expect(service.good).toEqual([view('a', 'good')]);
  });
});
