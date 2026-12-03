import {
  HttpContextToken,
  HttpErrorResponse,
  HttpEventType,
  HttpInterceptorFn,
} from '@angular/common/http';
import { Injector, inject } from '@angular/core';
import { catchError, tap, throwError } from 'rxjs';
import { ActiveContextService } from '../services/active-context.service';
import { CONNECTION_PROBE, ConnectionStateService } from '../services/connection-state.service';
import { DatasetStateService } from '../services/dataset-state.service';
import { PairRecoveryService } from '../services/pair-recovery.service';
import { ErrorContext, ToastService } from '../services/toast.service';
import { FIND_PASS_MISSING } from '../utils/find-pass';

/** The `error_code` of the 409 a received, read-only detector answers a change with. */
const DETECTOR_READ_ONLY = 'detector_read_only';

/**
 * Opt out of the global error toast for a single request.
 *
 * Use when the caller handles the failure itself (e.g. a probe that
 * expects 404, a retry loop, or a form that renders inline validation).
 * The error still propagates through ``catchError``/``error:`` handlers
 * exactly as before; only the global UI toast is suppressed.
 *
 * Example::
 *
 *     http.get('/api/foo', {
 *       context: new HttpContext().set(SKIP_ERROR_TOAST, true),
 *     });
 */
export const SKIP_ERROR_TOAST = new HttpContextToken<boolean>(() => false);

/**
 * Captures every failed HTTP response and pushes a structured
 * ``ErrorContext`` to ``ToastService`` as an error toast. Enriches the
 * response with the active dataset/detector IDs and the server-side
 * request_id (from the response body and/or ``X-Request-Id`` header).
 *
 * Repeating the same error (e.g. a retry loop hammering a broken
 * backend, or one backend condition surfacing from several in-flight
 * endpoints at once) replaces the existing toast via dedup key rather
 * than stacking duplicates. The key is the status + human message, not
 * the endpoint URL: a single condition like "Dataset is not loaded" can
 * be returned by several endpoints simultaneously, and the user should
 * see it once, not once per endpoint that happened to be in flight.
 *
 * This interceptor is also the chokepoint for the connection circuit
 * breaker ({@link ConnectionStateService}): it feeds every outcome to the
 * service (status 0 → network failure, any HTTP response → reachable) and,
 * while the breaker is tripped, short-circuits every non-probe request with
 * an immediate synthetic network error. Suppressing the request at the wire
 * is the only way to stop the browser console flooding with
 * `net::ERR_CONNECTION_REFUSED` (the browser logs those itself for every
 * real failed fetch; JS cannot mute them). Raw network errors (status 0) no
 * longer raise a toast — the offline banner is their single surface.
 *
 * Every failed response is offered to {@link PairRecoveryService} first, even
 * one that opted out of the toast, since any request can be the first to find
 * that the backend has lost the active pair. A 409 that service answers by
 * loading the pair again (#5155) raises no toast.
 *
 * A 409 `detector_read_only` (a change to a received detector that the UI's
 * own read-only gating did not stop) gets a toast of its own, with a Fork
 * action, instead of the generic error: the way out is a copy of one's own.
 *
 * A 409 `find_pass_missing` (Tune's test found its Find pass gone, #5730)
 * raises none: the Tune view scores again on it and says why in a toast of
 * its own.
 */
export const errorInterceptor: HttpInterceptorFn = (req, next) => {
  const toast = inject(ToastService);
  const ctx = inject(ActiveContextService);
  const connection = inject(ConnectionStateService);
  const pairRecovery = inject(PairRecoveryService);
  // Resolved only when a Fork is clicked (see `forkReadOnly`).
  const injector = inject(Injector);

  // Circuit breaker: while offline, suppress every request except the
  // recovery probe. Returns a synthetic status-0 error so callers'
  // existing error handlers (catchError → EMPTY, etc.) behave exactly as
  // they would for a real network failure, but no request hits the wire.
  if (connection.isOffline && !req.context.get(CONNECTION_PROBE)) {
    return throwError(
      () =>
        new HttpErrorResponse({
          status: 0,
          statusText: 'Offline (client circuit breaker)',
          url: req.url,
          error: new Error('Request suppressed: backend is offline. Click Retry to reconnect.'),
        }),
    );
  }

  // Read as the request goes out: see `PairRecoveryService.epoch`.
  const sentEpoch = pairRecovery.epoch;
  return next(req).pipe(
    tap((event) => {
      // Any full response proves the backend is reachable.
      if (event.type === HttpEventType.Response) connection.recordSuccess();
    }),
    catchError((err: unknown) => {
      if (!(err instanceof HttpErrorResponse)) {
        return throwError(() => err);
      }
      if (err.status === 0) {
        // True network failure: count it toward the offline threshold and
        // stay silent (no toast); the offline banner is the surface for this.
        connection.recordNetworkFailure();
        return throwError(() => err);
      }
      // A non-zero HTTP status means the server answered, so it is reachable
      // even though this request failed — clear any pending offline tally.
      connection.recordSuccess();
      const recovering = pairRecovery.absorb(err, sentEpoch);
      if (recovering || req.context.get(SKIP_ERROR_TOAST)) {
        return throwError(() => err);
      }
      const parsed = parseErrorBody(err);
      // Tune's test lost its Find pass (#5730): the view scores again, and
      // says why, itself.
      if (err.status === 409 && parsed.extra?.['error_code'] === FIND_PASS_MISSING) {
        return throwError(() => err);
      }
      if (err.status === 409 && parsed.extra?.['error_code'] === DETECTOR_READ_ONLY) {
        toastReadOnly(toast, injector, parsed);
        return throwError(() => err);
      }
      const requestId =
        parsed.requestId || err.headers?.get('X-Request-Id') || undefined;
      const datasetId = req.headers.get('X-Dataset-Id') || ctx.datasetId || undefined;
      const detectorId = req.headers.get('X-Detector-Id') || ctx.modelId || undefined;
      const url = stripOrigin(req.url);
      const errorCtx: ErrorContext = {
        message: parsed.message || defaultMessage(err),
        detail: parsed.detail,
        status: err.status,
        statusText: err.statusText,
        method: req.method,
        url,
        requestId,
        datasetId,
        detectorId,
        rawBody: parsed.rawBody,
        extra: parsed.extra,
        timestamp: new Date().toISOString(),
      };
      toast.error({
        message: errorCtx.message,
        detail: errorCtx.detail,
        errorContext: errorCtx,
        // Dedup on status + message (not the endpoint URL): the same
        // backend condition often surfaces from multiple endpoints at
        // once, and the user wants one toast for it, not one per URL.
        dedupKey: `http:${err.status}:${errorCtx.message}`,
      });
      return throwError(() => err);
    }),
  );
};

/**
 * The read-only refusal's toast: the server's sentence, and a Fork of the
 * detector it names (`detector_id` in the body). One toast however many
 * refused requests were in flight.
 */
function toastReadOnly(toast: ToastService, injector: Injector, parsed: ParsedBody): void {
  const detectorId = parsed.extra?.['detector_id'];
  const id = typeof detectorId === 'string' ? detectorId : '';
  toast.warning({
    message: parsed.message || 'This detector is a received, read-only copy; fork it to change it.',
    action: id
      ? {
          label: 'Fork',
          title: 'Make a copy of your own that you can edit',
          onClick: () => forkReadOnly(injector, id),
        }
      : undefined,
    dedupKey: `http:409:${DETECTOR_READ_ONLY}:${id}`,
  });
}

/**
 * The read-only toast's Fork. The flows service is imported here, at the
 * click, and never statically: every interceptor is on the eager path, and a
 * static import put the whole sharing stack there with it (the flows, the
 * capability probe, the sharing API and its nine endpoints; ~6kB of the
 * initial bundle, #5657) for a toast few sessions ever raise. It is resolved
 * from the injector rather than injected for a second reason too: it reaches
 * the network through `HttpClient`, which this interceptor is part of.
 * Returns the fork's promise so a caller can await it.
 */
async function forkReadOnly(injector: Injector, id: string): Promise<void> {
  const { DetectorSharingFlowsService } = await import('../services/detector-sharing-flows.service');
  const name = injector.get(DatasetStateService).detectorById().get(id)?.name;
  await injector.get(DetectorSharingFlowsService).fork({ id, name }, { askName: true });
}

interface ParsedBody {
  message?: string;
  detail?: string;
  requestId?: string;
  rawBody?: string;
  extra?: Record<string, unknown>;
}

function parseErrorBody(err: HttpErrorResponse): ParsedBody {
  const body = err.error;
  // String body: usually a non-JSON error page (HTML or plain text).
  if (typeof body === 'string') {
    return { rawBody: body.length > 4000 ? body.slice(0, 4000) + '…' : body };
  }
  if (body && typeof body === 'object') {
    const obj = body as Record<string, unknown>;
    // The one backend error envelope (see vtsearch/errors.py):
    // {code, status, message, request_id, errors?, detail?, ...extra}.
    const message = pickString(obj, 'message');
    const detail = pickString(obj, 'detail');
    const requestId = pickString(obj, 'request_id');
    // Surface any other top-level fields (e.g. missing_fields, available,
    // error_code, errors) so they show up in the "extra" section. `code`
    // and `status` are the numeric HTTP status and its name, which the
    // toast already renders from the HttpErrorResponse itself.
    const known = new Set(['code', 'status', 'message', 'detail', 'request_id']);
    const extra: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(obj)) {
      if (!known.has(k)) extra[k] = v;
    }
    let rawBody: string | undefined;
    try {
      rawBody = JSON.stringify(obj, null, 2);
    } catch {
      rawBody = undefined;
    }
    return {
      message,
      detail,
      requestId,
      rawBody,
      extra: Object.keys(extra).length > 0 ? extra : undefined,
    };
  }
  return {};
}

function pickString(obj: Record<string, unknown>, key: string): string | undefined {
  const v = obj[key];
  return typeof v === 'string' && v.length > 0 ? v : undefined;
}

function defaultMessage(err: HttpErrorResponse): string {
  if (err.status === 0) return 'Network error: could not reach the server.';
  return `Request failed (${err.status}${err.statusText ? ` ${err.statusText}` : ''}).`;
}

function stripOrigin(url: string): string {
  // Show paths as ``/api/foo``, not the full origin.
  try {
    if (url.startsWith('http://') || url.startsWith('https://')) {
      const u = new URL(url);
      return u.pathname + u.search;
    }
  } catch {
    // fall through
  }
  return url;
}
