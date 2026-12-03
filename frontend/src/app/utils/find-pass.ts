/**
 * Tune's test of the line losing its Find pass (#5730). Kept apart from
 * `line-test.ts`, with no imports, because the error interceptor, which is in
 * the initial bundle, reads it too.
 */

/**
 * The `error_code` of the 409 a test verb answers when the detector holds no
 * Find pass on this dataset (#5730): never scored, or its scores were dropped
 * because a request named the detector with another dataset. The Tune view
 * scores again on it, so the error interceptor raises no toast for it.
 */
export const FIND_PASS_MISSING = 'find_pass_missing';

/** A test verb's `find_pass_missing` refusal: the dataset that dropped the pass (`''` when none did) and the server's words. */
export interface LostPass {
  usedOn: string;
  message: string;
}

/** The refusal *err* carries when it is `find_pass_missing`, else null. */
export function lostPassFrom(err: unknown): LostPass | null {
  const e = err as { status?: number; error?: { error_code?: unknown; used_on?: unknown; message?: unknown } } | null;
  if (e?.status !== 409 || e.error?.error_code !== FIND_PASS_MISSING) return null;
  const usedOn = typeof e.error.used_on === 'string' ? e.error.used_on : '';
  const message = typeof e.error.message === 'string' && e.error.message ? e.error.message : 'Nothing to test: score the dataset again.';
  return { usedOn, message };
}
