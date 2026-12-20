import {
  Injectable,
  Signal,
  computed,
  effect,
  inject,
  isSignal,
  linkedSignal,
  signal,
} from '@angular/core';
import { rxResource } from '@angular/core/rxjs-interop';
import { Observable } from 'rxjs';
import { tap } from 'rxjs/operators';
import type { AppSettings } from '../generated/api-client/models/app-settings';
import type { SettingsUpdate } from '../generated/api-client/models/settings-update';
import { SettingsApiService } from './settings-api.service';
import { MetricsAttributeValue, MetricsEvent, MetricsService } from './metrics.service';
import { ANIMATIONS_OFF_CLASS, ANIMATIONS_ON_CLASS } from '../utils/reduced-motion';

/**
 * Keys the app writes on the user's behalf rather than by their choice, so a
 * change to one is not a setting the user touched: `used_features` records a
 * feature's first use (it retires a hint), and `recent_sessions` follows the
 * pairs the user opens.
 */
const UNTRACKED_SETTINGS: ReadonlySet<string> = new Set(['used_features', 'recent_sessions']);

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

function sameValue(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

/** `{ value }` when `value` is a scalar worth recording, else nothing. */
function scalar(value: unknown): { value?: MetricsAttributeValue } {
  return typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean' ? { value } : {};
}

/**
 * The `settingChanged` metrics events (#5475) for a settings write: one per
 * key in `keys` whose value differs between `before` and `after`, carrying
 * the new value when it is a scalar. A per-media-type dict (panel widths,
 * thumbnail sizes, focus modes, …) yields one event per media type that
 * changed, with the type as `entry`, so a write that carries a whole dict, or
 * every key (the Settings dialog's Reset), counts only what actually moved.
 */
export function settingChangeEvents(
  keys: readonly string[],
  before: object,
  after: object,
): MetricsEvent[] {
  const events: MetricsEvent[] = [];
  for (const key of keys) {
    if (UNTRACKED_SETTINGS.has(key)) continue;
    const prev = (before as Record<string, unknown>)[key];
    const next = (after as Record<string, unknown>)[key];
    if (sameValue(prev, next)) continue;
    if (isPlainObject(prev) || isPlainObject(next)) {
      const prevDict = isPlainObject(prev) ? prev : {};
      const nextDict = isPlainObject(next) ? next : {};
      for (const entry of new Set([...Object.keys(prevDict), ...Object.keys(nextDict)])) {
        if (sameValue(prevDict[entry], nextDict[entry])) continue;
        events.push({ group: 'settingChanged', attributes: { key, entry, ...scalar(nextDict[entry]) } });
      }
    } else {
      events.push({ group: 'settingChanged', attributes: { key, ...scalar(next) } });
    }
  }
  return events;
}

/**
 * App-settings store, migrated onto Angular's reactive resource primitives
 * (see `docs/plans/httpresource-migration.md`). The GET is driven by an
 * `rxResource` wrapping the existing generated-client method
 * (`SettingsApiService.getSettings()`), so it keeps the typed client and the
 * interceptor chain while dropping the hand-rolled subscribe/`BehaviorSubject`
 * bookkeeping. The public surface is signal-based: read `settingsSignal()`
 * (and `isLoading()` / `error()`); call `load()`/`update()`/`clear()` to drive
 * it. Consumers react with `effect()` rather than subscribing to an Observable.
 */
/**
 * A single `{media_type: value}` settings preference, resolved for one
 * media type.
 *
 * Handed out by {@link SettingsStateService.perMediaType}. `value` is a
 * `computed` over the settings signal and the caller's media-type signal, so it
 * is a first-class reactive dependency: a template that reads it repaints when
 * either changes, with no shadow dict to hydrate and no `effect()` to mirror it
 * (see `docs/FRONTEND.md` section 5). `set` writes one media type's entry back,
 * merging into the live dict so sibling media types survive.
 */
export interface PerMediaTypePref<T> {
  /** The preference for the active media type, or the default when unset. */
  readonly value: Signal<T>;
  /** The whole `{media_type: value}` dict as currently loaded. */
  readonly dict: Signal<Record<string, T>>;
  /**
   * Persist `next` for the active media type, preserving every other type's
   * entry. Returns `null` and sends nothing when the media type is empty
   * (nothing to key the write on), or when no settings have loaded (nothing to
   * merge into: before the first load lands, or after it failed).
   *
   * The merge is taken from the live dict, so it depends on the settings signal
   * never reading as empty while the values are merely in flight — see
   * {@link SettingsStateService.load}.
   */
  set(next: T): Observable<AppSettings> | null;
}

/** A writable `AppSettings` key. */
export type SettingsKey = keyof AppSettings & string;

/** Options for {@link SettingsStateService.perMediaType}. */
export interface PerMediaTypeOptions<T> {
  /** Value to report when the dict has no entry for the active media type. */
  fallback: T;
  /**
   * Optional normalizer applied to a stored value. Return `undefined` to reject
   * it and fall back — that is how a clamp, an enum-membership check, or a
   * type guard against a hand-edited settings file is expressed.
   */
  coerce?: (raw: unknown) => T | undefined;
}

@Injectable({ providedIn: 'root' })
export class SettingsStateService {
  private readonly settingsApi = inject(SettingsApiService);
  private readonly metrics = inject(MetricsService);

  // A monotonic load counter doubles as the resource request. `0` means
  // "not requested yet" -> `params()` returns `undefined` -> the resource stays
  // idle (no fetch). The FIRST `load()` bumps the counter, which changes the
  // request and so runs the loader; later ones reload in place instead, which
  // keeps the last value while the refetch is in flight (see `load()`).
  private readonly loadCount = signal(0);

  private readonly resource = rxResource({
    params: () => (this.loadCount() === 0 ? undefined : this.loadCount()),
    stream: () => this.settingsApi.getSettings(),
  });

  /**
   * What the resource reports, read so that it can never throw. An
   * `rxResource`'s `value()` **throws** `ResourceValueError` while the resource
   * is in the error state rather than returning `undefined`, so it is read only
   * behind `hasValue()`, which is `false` there. `failed` tracks the error
   * separately: while it is set, `value` is `null` because the fetch failed,
   * not because settings are known to be empty.
   */
  private readonly reported = computed(() => ({
    value: this.resource.hasValue() ? this.resource.value() : null,
    failed: this.resource.error() != null,
  }));

  /**
   * Canonical settings signal: `null` until the first successful load (or after
   * `clear()`). **Never throws.** A failed fetch leaves it where it was: `null`
   * if nothing has ever loaded, otherwise the last good value, as a refetch in
   * flight does (see {@link load}). That holds through a retry of the failed
   * fetch too. {@link error} says the fetch failed.
   */
  readonly settingsSignal: Signal<AppSettings | null> = linkedSignal<
    { value: AppSettings | null; failed: boolean },
    AppSettings | null
  >({
    source: this.reported,
    computation: (now, previous) => (now.failed ? (previous?.value ?? null) : now.value),
  }).asReadonly();

  /** True while a settings fetch is in flight. */
  readonly isLoading = this.resource.isLoading;

  /** The error from the last failed fetch, if any. */
  readonly error = this.resource.error;

  constructor() {
    // Reflect document-level effects of settings whenever the resolved value
    // changes (load, update, or clear). This mirrors the "Show Animations"
    // pulldown onto `<html>`: "Hide" adds the `animations-off` class and "Show"
    // adds the `animations-on` class (which forces motion on even against an OS
    // reduce-motion request); "OS Setting" leaves both off so the platform
    // preference governs. The global stylesheet and `prefersReducedMotion()`
    // both honor these classes so the one setting governs every decorative
    // animation at once.
    effect(() => {
      const settings = this.settingsSignal();
      if (typeof document !== 'undefined') {
        const mode = settings?.show_animations;
        const root = document.documentElement.classList;
        root.toggle(ANIMATIONS_OFF_CLASS, mode === 'hide');
        root.toggle(ANIMATIONS_ON_CLASS, mode === 'show');
      }
    });
  }

  /**
   * Fetch (or refetch) settings from the server. No-op while a fetch is in
   * flight.
   *
   * A **refetch goes through `reload()`**, not through another bump of the
   * request counter. Both re-run the loader, but changing the request throws
   * the resource's stream away, so `value()` — and with it `settingsSignal()` —
   * reverts to `null` for the length of the round-trip; `reload()` keeps the
   * last value and only flips `isLoading()`. That window is not cosmetic:
   * `load()` is called from half a dozen components' init hooks, so it lands
   * regularly on a mounted view, and while it is open every consumer reads
   * "no settings yet". Two things go wrong there.
   *
   * - **Values flicker.** A preference resolved through the null reports its
   *   default and then snaps back — panel widths, thumbnail sizes, focus modes.
   * - **A concurrent write destroys data.** A `{media_type: value}` write
   *   merges into the dict it can see; against a null that merge yields
   *   `{[mediaType]: value}` alone, and `PUT /api/settings` *replaces* the
   *   stored dict — so every other media type's entry is silently dropped.
   *   {@link perMediaType} is exactly this shape, which is why its `set()` also
   *   refuses to write while the signal is `null` (a first load in flight, or
   *   one that failed).
   *
   * The first load still bumps the counter: there is nothing to reload yet.
   */
  load(): void {
    if (this.resource.isLoading()) return;
    if (this.loadCount() > 0 && this.resource.reload()) return;
    this.loadCount.update((n) => n + 1);
  }

  /**
   * Write `changes` and adopt the server's answer. Each key whose value the
   * write actually changed is logged as a `settingChanged` metrics event
   * (#5475); with nothing loaded yet there is no "before" to compare, so
   * nothing is logged.
   */
  update(changes: SettingsUpdate): Observable<AppSettings> {
    const before = this.settingsSignal();
    return this.settingsApi.updateSettings(changes).pipe(
      tap((updated) => {
        this.resource.set(updated);
        if (!before) return;
        for (const event of settingChangeEvents(Object.keys(changes), before, updated)) {
          this.metrics.logEvent(event);
        }
      }),
    );
  }

  /**
   * Bind one `{media_type: value}` settings key to a media-type signal.
   *
   * This is the sanctioned shape for a per-media-type preference. It replaces
   * the read/coerce/merge-write dance that used to be written longhand at every
   * consumer — a shadow `Record` field, an `effect()` mirroring the settings
   * signal into it, a second `effect()` re-deriving the value on a media-type
   * switch, and a bespoke spread on the way back out.
   *
   * Two things fall out of collapsing that into a `computed`:
   *
   * - **Reactivity is structural.** The returned `value` is a real signal, so a
   *   template binding tracks it and repaints under zoneless change detection
   *   on its own, rather than depending on some co-located `effect()` in the
   *   same component happening to dirty the view.
   * - **There is no mirror to go stale.** The old shadow dicts were hydrated
   *   behind an `if (dict && typeof dict === 'object')` guard, so a key that
   *   went absent server-side left the last-seen copy in place forever. Reading
   *   through a `computed` has no such state.
   *
   * @param key       the `AppSettings` key holding the dict, or a signal of one
   *                  where the key itself varies (`view-controls` picks
   *                  `focus_mode_left` / `_right` / `_popup` from its `side`
   *                  input).
   * @param mediaType signal carrying the active media type (`''` when unknown).
   * @param options   `fallback`, plus an optional `coerce` that rejects an
   *                  out-of-range or unrecognized stored value by returning
   *                  `undefined`.
   */
  perMediaType<T>(
    key: SettingsKey | Signal<SettingsKey>,
    mediaType: Signal<string>,
    options: PerMediaTypeOptions<T>,
  ): PerMediaTypePref<T> {
    const keySignal: Signal<SettingsKey> = isSignal(key) ? key : computed(() => key);

    const dict = computed<Record<string, T>>(() => {
      const raw = this.settingsSignal()?.[keySignal()];
      return raw && typeof raw === 'object' && !Array.isArray(raw)
        ? (raw as Record<string, T>)
        : {};
    });

    const value = computed<T>(() => {
      const mt = mediaType();
      if (!mt) return options.fallback;
      const raw = dict()[mt];
      if (raw === undefined) return options.fallback;
      if (!options.coerce) return raw;
      const coerced = options.coerce(raw);
      return coerced === undefined ? options.fallback : coerced;
    });

    return {
      value,
      dict,
      set: (next: T) => {
        const mt = mediaType();
        if (!mt) return null;
        // Merge, never replace: dropping the other media types' entries here is
        // the one way this helper could silently destroy user data. So with no
        // settings to merge into (nothing has loaded yet, or the load failed)
        // there is nothing safe to send: `dict()` reads `{}` there, and the PUT
        // would replace the stored dict with this one entry.
        if (this.settingsSignal() === null) return null;
        const merged = { ...dict(), [mt]: next };
        return this.update({ [keySignal()]: merged } as unknown as SettingsUpdate);
      },
    };
  }

  clear(): void {
    this.resource.set(undefined);
  }
}
