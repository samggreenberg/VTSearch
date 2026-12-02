import { TestBed } from '@angular/core/testing';
import { HttpTestingController } from '@angular/common/http/testing';
import { HttpClient, HttpContext, HttpErrorResponse } from '@angular/common/http';
import { Router } from '@angular/router';
import { Subject } from 'rxjs';

import { errorInterceptor, SKIP_ERROR_TOAST } from './error.interceptor';
import { ActiveContextService } from '../services/active-context.service';
import { CONNECTION_PROBE, ConnectionStateService } from '../services/connection-state.service';
import { ContextSwitchService } from '../services/context-switch.service';
import { DetectorSharingFlowsService } from '../services/detector-sharing-flows.service';
import { SortingApiService } from '../services/sorting-api.service';
import { ToastService } from '../services/toast.service';
import { provideHttpTesting } from '../testing/test-providers';

/**
 * The error interceptor is the global error-to-toast funnel and the
 * connection circuit-breaker chokepoint. It carries the most logic of the
 * four interceptors, so these tests exercise: error-body parsing, context
 * enrichment, the SKIP_ERROR_TOAST opt-out, the silent status-0 path, and
 * the offline breaker (suppression + probe passthrough).
 */
describe('errorInterceptor', () => {
  let http: HttpClient;
  let httpMock: HttpTestingController;
  let toast: { error: ReturnType<typeof vi.fn> };
  let ctx: ActiveContextService;
  let connection: ConnectionStateService;

  beforeEach(() => {
    toast = { error: vi.fn() };
    TestBed.configureTestingModule({
      providers: [
        ...provideHttpTesting(errorInterceptor),
        { provide: ToastService, useValue: toast },
      ],
    });
    http = TestBed.inject(HttpClient);
    httpMock = TestBed.inject(HttpTestingController);
    ctx = TestBed.inject(ActiveContextService);
    connection = TestBed.inject(ConnectionStateService);
  });

  afterEach(() => httpMock.verify());

  function tripOffline(): void {
    connection.recordNetworkFailure();
    connection.recordNetworkFailure();
    connection.recordNetworkFailure();
  }

  it('pushes a structured error toast for a non-zero HTTP status', () => {
    let caught: HttpErrorResponse | undefined;
    http.get('/api/foo').subscribe({ error: (e: HttpErrorResponse) => (caught = e) });
    httpMock
      .expectOne('/api/foo')
      .flush(
        { code: 500, status: 'Internal Server Error', message: 'Boom', detail: 'more detail', request_id: 'req-1' },
        { status: 500, statusText: 'Server Error' },
      );

    expect(toast.error).toHaveBeenCalledTimes(1);
    const arg = toast.error.mock.calls[0][0];
    expect(arg.message).toBe('Boom');
    expect(arg.detail).toBe('more detail');
    expect(arg.dedupKey).toBe('http:500:Boom');
    expect(arg.errorContext.status).toBe(500);
    expect(arg.errorContext.statusText).toBe('Server Error');
    expect(arg.errorContext.method).toBe('GET');
    expect(arg.errorContext.url).toBe('/api/foo');
    expect(arg.errorContext.requestId).toBe('req-1');
    // The failure still propagates to the caller unchanged.
    expect(caught).toBeInstanceOf(HttpErrorResponse);
    expect(caught?.status).toBe(500);
  });

  it('enriches the error context with the active dataset/detector ids', () => {
    ctx.setActive('ds-9', 'mdl-3');
    http.get('/api/foo').subscribe({ error: () => {} });
    httpMock.expectOne('/api/foo').flush({ message: 'x' }, { status: 400, statusText: 'Bad Request' });

    const arg = toast.error.mock.calls[0][0];
    expect(arg.errorContext.datasetId).toBe('ds-9');
    expect(arg.errorContext.detectorId).toBe('mdl-3');
  });

  it('falls back to the X-Request-Id header when the body has no request_id', () => {
    http.get('/api/foo').subscribe({ error: () => {} });
    httpMock
      .expectOne('/api/foo')
      .flush(
        { message: 'x' },
        { status: 500, statusText: 'err', headers: { 'X-Request-Id': 'hdr-1' } },
      );

    expect(toast.error.mock.calls[0][0].errorContext.requestId).toBe('hdr-1');
  });

  it('surfaces unknown top-level body fields under extra', () => {
    http.get('/api/foo').subscribe({ error: () => {} });
    httpMock
      .expectOne('/api/foo')
      .flush(
        { code: 422, status: 'Unprocessable Content', message: 'x', missing_fields: ['a', 'b'] },
        { status: 422, statusText: 'err' },
      );

    // ``code`` and ``status`` are envelope furniture the toast already
    // renders from the HttpErrorResponse, so they stay out of ``extra``.
    expect(toast.error.mock.calls[0][0].errorContext.extra).toEqual({
      missing_fields: ['a', 'b'],
    });
  });

  it('captures a non-JSON string body as rawBody and uses a default message', () => {
    http.get('/api/foo', { responseType: 'text' }).subscribe({ error: () => {} });
    httpMock
      .expectOne('/api/foo')
      .flush('<html>503</html>', { status: 503, statusText: 'Service Unavailable' });

    const arg = toast.error.mock.calls[0][0];
    expect(arg.errorContext.rawBody).toBe('<html>503</html>');
    expect(arg.message).toBe('Request failed (503 Service Unavailable).');
  });

  it('suppresses the toast when SKIP_ERROR_TOAST is set but still propagates the error', () => {
    let caught: HttpErrorResponse | undefined;
    http
      .get('/api/foo', { context: new HttpContext().set(SKIP_ERROR_TOAST, true) })
      .subscribe({ error: (e: HttpErrorResponse) => (caught = e) });
    httpMock.expectOne('/api/foo').flush({ message: 'x' }, { status: 500, statusText: 'err' });

    expect(toast.error).not.toHaveBeenCalled();
    expect(caught?.status).toBe(500);
  });

  it('stays silent on a network error (status 0) and never toasts', () => {
    let caught: HttpErrorResponse | undefined;
    http.get('/api/foo').subscribe({ error: (e: HttpErrorResponse) => (caught = e) });
    httpMock.expectOne('/api/foo').error(new ProgressEvent('error'));

    expect(toast.error).not.toHaveBeenCalled();
    expect(caught).toBeInstanceOf(HttpErrorResponse);
    expect(caught?.status).toBe(0);
  });

  it('trips the connection breaker after repeated network failures', () => {
    for (let i = 0; i < 3; i++) {
      http.get('/api/foo').subscribe({ error: () => {} });
      httpMock.expectOne('/api/foo').error(new ProgressEvent('error'));
    }
    expect(connection.isOffline).toBe(true);
  });

  it('records reachability on a successful response, resetting the failure tally', () => {
    connection.recordNetworkFailure();
    connection.recordNetworkFailure();

    http.get('/api/foo').subscribe();
    httpMock.expectOne('/api/foo').flush({ ok: true });

    // The success reset the tally, so a single further failure must not trip.
    http.get('/api/bar').subscribe({ error: () => {} });
    httpMock.expectOne('/api/bar').error(new ProgressEvent('error'));
    expect(connection.isOffline).toBe(false);
  });

  it('short-circuits non-probe requests while offline without hitting the wire', () => {
    tripOffline();
    expect(connection.isOffline).toBe(true);

    let caught: HttpErrorResponse | undefined;
    http.get('/api/foo').subscribe({ error: (e: HttpErrorResponse) => (caught = e) });

    // The request must never reach the backend.
    httpMock.expectNone('/api/foo');
    expect(caught).toBeInstanceOf(HttpErrorResponse);
    expect(caught?.status).toBe(0);
    expect(toast.error).not.toHaveBeenCalled();
  });

  it('lets the connection probe through the offline breaker', () => {
    tripOffline();
    http
      .get('/healthz', { context: new HttpContext().set(CONNECTION_PROBE, true), responseType: 'text' })
      .subscribe();
    httpMock.expectOne('/healthz').flush('ok');
    expect(connection.isOffline).toBe(false);
  });
});

/**
 * Issue #5155: a server restart left an open Train tab polling `/api/votes` for
 * a pair the new process had never loaded. Every tick 409'd
 * `detector_not_loaded` under the global toast and nothing loaded the pair
 * again. These run the real `PairRecoveryService` behind the interceptor, with
 * the switch and the router stubbed.
 */
describe('errorInterceptor: a 409 for the pair the backend lost (#5155)', () => {
  let sortingApi: SortingApiService;
  let httpMock: HttpTestingController;
  let toast: { error: ReturnType<typeof vi.fn>; info: ReturnType<typeof vi.fn>; success: ReturnType<typeof vi.fn> };
  let contextSwitch: { switching: boolean; reloadActivePair: ReturnType<typeof vi.fn> };
  let router: { url: string; navigate: ReturnType<typeof vi.fn> };

  beforeEach(() => {
    toast = { error: vi.fn(), info: vi.fn(() => 1), success: vi.fn() };
    contextSwitch = { switching: false, reloadActivePair: vi.fn(() => new Subject<void>()) };
    router = { url: '/label/ds1/det1', navigate: vi.fn(() => Promise.resolve(true)) };
    TestBed.configureTestingModule({
      providers: [
        ...provideHttpTesting(errorInterceptor),
        { provide: ToastService, useValue: toast },
        { provide: ContextSwitchService, useValue: contextSwitch },
        { provide: Router, useValue: router },
      ],
    });
    sortingApi = TestBed.inject(SortingApiService);
    httpMock = TestBed.inject(HttpTestingController);
    TestBed.inject(ActiveContextService).setActivePair('ds1', 'det1');
  });

  afterEach(() => httpMock.verify());

  function flushNotLoaded(url: string): void {
    httpMock.expectOne(url).flush(
      {
        code: 409,
        status: 'Conflict',
        message: 'Detector is not loaded',
        request_id: '94783c38b351',
        error_code: 'detector_not_loaded',
        detector_id: 'det1',
      },
      { status: 409, statusText: 'Conflict' },
    );
  }

  it('loads the pair again instead of toasting when /api/votes 409s with no switch in flight', () => {
    let caught: HttpErrorResponse | undefined;
    sortingApi.getVotes().subscribe({ error: (e: HttpErrorResponse) => (caught = e) });
    flushNotLoaded('/api/votes');

    expect(toast.error).not.toHaveBeenCalled();
    expect(contextSwitch.reloadActivePair).toHaveBeenCalledTimes(1);
    // The poll still sees its failed tick, which `adaptivePoll` skips.
    expect(caught?.status).toBe(409);
  });

  it('raises no toast and starts no reload for a 409 that lands mid-switch (#3644)', () => {
    contextSwitch.switching = true;

    sortingApi.getVotes().subscribe({ error: () => undefined });
    flushNotLoaded('/api/votes');
    sortingApi.getLabelingStatus().subscribe({ error: () => undefined });
    flushNotLoaded('/api/labeling-status');

    expect(toast.error).not.toHaveBeenCalled();
    expect(contextSwitch.reloadActivePair).not.toHaveBeenCalled();
  });

  it('starts the reload from a request that opted out of the toast, too', () => {
    sortingApi.getLabelingStatus().subscribe({ error: () => undefined });
    flushNotLoaded('/api/labeling-status');

    expect(contextSwitch.reloadActivePair).toHaveBeenCalledTimes(1);
  });

  it('still toasts the 409 when no view is showing the pair', () => {
    router.url = '/dashboard';

    sortingApi.getVotes().subscribe({ error: () => undefined });
    flushNotLoaded('/api/votes');

    expect(contextSwitch.reloadActivePair).not.toHaveBeenCalled();
    expect(toast.error).toHaveBeenCalledTimes(1);
    expect(toast.error.mock.calls[0][0].message).toBe('Detector is not loaded');
  });
});

describe('errorInterceptor: a read-only detector', () => {
  let http: HttpClient;
  let httpMock: HttpTestingController;
  let toast: { error: ReturnType<typeof vi.fn>; warning: ReturnType<typeof vi.fn> };
  let fork: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    toast = { error: vi.fn(), warning: vi.fn() };
    fork = vi.fn().mockResolvedValue(null);
    TestBed.configureTestingModule({
      providers: [
        ...provideHttpTesting(errorInterceptor),
        { provide: ToastService, useValue: toast },
        { provide: DetectorSharingFlowsService, useValue: { fork } },
      ],
    });
    http = TestBed.inject(HttpClient);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  const readOnlyBody = {
    code: 409,
    status: 'Conflict',
    message: "Detector 'Cats' is a received, read-only copy of ana's; fork it to change it.",
    error_code: 'detector_read_only',
    detector_id: 'd1',
    remote_owner: 'ana',
  };

  it('answers a 409 detector_read_only with a toast whose action forks the detector', async () => {
    let caught: HttpErrorResponse | undefined;
    http.post('/api/votes', {}).subscribe({ error: (e: HttpErrorResponse) => (caught = e) });
    httpMock.expectOne('/api/votes').flush(readOnlyBody, { status: 409, statusText: 'Conflict' });

    // The error still reaches the caller; only the generic toast is replaced.
    expect(caught?.status).toBe(409);
    expect(toast.error).not.toHaveBeenCalled();
    expect(toast.warning).toHaveBeenCalledTimes(1);
    const shown = toast.warning.mock.calls[0][0];
    expect(shown.message).toBe(readOnlyBody.message);
    expect(shown.action.label).toBe('Fork');

    // The flows service is imported at the click (#5657), so the fork lands
    // once that import resolves; the action returns its promise.
    await shown.action.onClick();
    expect(fork).toHaveBeenCalledWith(expect.objectContaining({ id: 'd1' }), { askName: true });
  });

  it('keeps the generic error toast for any other 409', () => {
    http.post('/api/votes', {}).subscribe({ error: () => undefined });
    httpMock
      .expectOne('/api/votes')
      .flush(
        { code: 409, status: 'Conflict', message: 'A detector with this name already exists.' },
        { status: 409, statusText: 'Conflict' },
      );
    expect(toast.warning).not.toHaveBeenCalled();
    expect(toast.error).toHaveBeenCalledTimes(1);
  });

  it('stays silent for a request that opted out of toasts', () => {
    http
      .post('/api/votes', {}, { context: new HttpContext().set(SKIP_ERROR_TOAST, true) })
      .subscribe({ error: () => undefined });
    httpMock.expectOne('/api/votes').flush(readOnlyBody, { status: 409, statusText: 'Conflict' });
    expect(toast.warning).not.toHaveBeenCalled();
    expect(toast.error).not.toHaveBeenCalled();
  });
});

// #5730: Tune's test found its Find pass gone. The view scores again and says
// why itself, so a generic "Code 409" toast would only be a dead end beside it.
describe('errorInterceptor: a lost Find pass', () => {
  let http: HttpClient;
  let httpMock: HttpTestingController;
  let toast: { error: ReturnType<typeof vi.fn>; warning: ReturnType<typeof vi.fn> };

  beforeEach(() => {
    toast = { error: vi.fn(), warning: vi.fn() };
    TestBed.configureTestingModule({
      providers: [...provideHttpTesting(errorInterceptor), { provide: ToastService, useValue: toast }],
    });
    http = TestBed.inject(HttpClient);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  it('raises no toast for a 409 find_pass_missing, and the caller still gets the error', () => {
    let caught: HttpErrorResponse | undefined;
    http.post('/api/line-test/start', {}).subscribe({ error: (e: HttpErrorResponse) => (caught = e) });
    httpMock.expectOne('/api/line-test/start').flush(
      {
        code: 409,
        status: 'Conflict',
        message: 'Nothing to test yet: score the dataset first.',
        error_code: 'find_pass_missing',
        used_on: '',
      },
      { status: 409, statusText: 'Conflict' },
    );
    expect(caught?.status).toBe(409);
    expect(toast.error).not.toHaveBeenCalled();
    expect(toast.warning).not.toHaveBeenCalled();
  });
});
