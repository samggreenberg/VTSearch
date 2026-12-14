import { Injectable, Signal, inject, signal } from '@angular/core';
import { SettingsStateService } from '../../services/settings-state.service';
import { coerceFocusMode, type FocusMode } from '../../utils/settings-coerce';

/**
 * Per-media-type panel display preferences for `vt-label-view`: the active
 * media type, and the left/right focus modes keyed on it.
 *
 * The grid icon sizes and the saved panel widths, also kept per media type,
 * are `PanelLayoutService`'s, which reads this service's {@link mediaType}.
 *
 * Each preference is a `PerMediaTypePref` built by
 * `SettingsStateService.perMediaType`, so the values are `computed`s over the
 * settings signal rather than fields mirrored out of it. That matters for two
 * reasons beyond brevity:
 *
 * - The public getters below are read from `label-view.component.html` through
 *   the component's pass-through getters. They used to return **plain fields**
 *   written from an HTTP continuation, with no signal anywhere in the chain —
 *   not the getter-over-signal shape `docs/FRONTEND.md` section 5 sanctions.
 *   They rendered correctly only because a co-located `effect()` in
 *   `LabelViewComponent` happened to dirty the same view. Now the dependency
 *   is real and the binding repaints on its own.
 * - There is no longer a hydration step (`loadFromSettings`) or a shadow dict
 *   that can outlive the value it mirrored.
 */
@Injectable()
export class LabelViewPanelStateService {
  private settingsState = inject(SettingsStateService);

  private readonly _currentMediaType = signal('');
  /** The active media type as a signal, for `computed`s built on top of it. */
  readonly mediaType: Signal<string> = this._currentMediaType.asReadonly();

  private readonly focusLeft = this.settingsState.perMediaType<FocusMode>(
    'focus_mode_left',
    this.mediaType,
    { fallback: 'click', coerce: coerceFocusMode },
  );
  private readonly focusRight = this.settingsState.perMediaType<FocusMode>(
    'focus_mode_right',
    this.mediaType,
    { fallback: 'click', coerce: coerceFocusMode },
  );

  setMediaType(mediaType: string): void {
    this._currentMediaType.set(mediaType);
  }

  get focusModeLeft(): FocusMode {
    return this.focusLeft.value();
  }

  get focusModeRight(): FocusMode {
    return this.focusRight.value();
  }
}
