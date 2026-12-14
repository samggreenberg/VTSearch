import { DestroyRef, Injectable, Signal, WritableSignal, computed, effect, inject, signal, untracked } from '@angular/core';
import { SettingsStateService, type PerMediaTypePref } from './settings-state.service';
import type { PanelSide } from './panel-hide-state.service';
import { iconSizeToGoalWidth, snapPanelWidthToGridColumns } from '../utils/grid-icon-size';
import { coerceNonEmptyString, coercePx } from '../utils/settings-coerce';

const SIDES: readonly PanelSide[] = ['left', 'right'];

/** The panel component on each side, whose grid a snap measures. */
const PANEL_SELECTOR: Record<PanelSide, string> = {
  left: 'vt-left-panel',
  right: 'vt-right-panel',
};

/** What a three-panel view hands {@link PanelLayoutService.attach}. */
export interface PanelLayoutHost {
  /** The `.layout` grid; the widths are written to it as `--left-width` / `--right-width`. */
  readonly layout: () => HTMLElement;
  /** The media type the saved widths and icon sizes are kept per. Empty until medias load. */
  readonly mediaType: Signal<string>;
  /** Whether each side is folded to its strip (#4673). Each view decides its own. */
  readonly leftCollapsed: Signal<boolean>;
  readonly rightCollapsed: Signal<boolean>;
  /** Open a folded side: its divider was dragged out past the panel's minimum. */
  readonly open: (side: PanelSide) => void;
  /**
   * Truthy while each side's grid is mounted. A snap that found no grid is owed
   * (see {@link PanelLayoutService}), and is paid once this turns on with the
   * side open.
   */
  readonly leftGrid: Signal<unknown>;
  readonly rightGrid: Signal<unknown>;
}

/**
 * The side panels' widths in the three-panel views, Train (`vt-label-view`)
 * and Tune (`vt-find-view`) (#5795). Provide it on the view and call
 * {@link attach} from the view's constructor.
 *
 * Both views read the same per-media-type settings (`panel_pct_*` for the saved
 * widths, `grid_icon_size_*` for the grids), so a width saved in one is restored
 * in the other. They used to carry a copy each of the code that drags, snaps
 * and restores those widths, and Tune's copy lacked two of Train's behaviours.
 * Here there is one copy:
 *
 * - **Drag.** The template binds each divider's `vtPanelResize` outputs to
 *   {@link onWidthChange} and {@link onResizeEnd}. A folded side opens once
 *   its divider is dragged out past the panel's minimum.
 * - **Pop tight on release.** Releasing a divider snaps the panel down to the
 *   narrowest width that still shows the same number of grid columns, so no
 *   gap is left after the last column, and saves the width.
 * - **Snap on load.** On entry and after a pair switch the saved width is
 *   restored as it was, which may be wider than the grid needs. The same snap
 *   runs once the medias land, so the gap is never seen.
 * - **Auto-pop.** An icon-size change reflows the grid but leaves the panel
 *   at its old width. Once the size has stayed put for {@link AUTO_POP_DELAY}
 *   ms, the panel pops tight again. A media-type switch never pops: the
 *   goal-width change it carries is taken as the new baseline.
 * - **Owed snaps.** A side with no grid to measure (folded, or on a tab
 *   without one) owes its snap. The snap runs once that side is open with
 *   its grid mounted.
 *
 * Live dragging writes the width straight to the CSS variable. Each pop
 * animates through the `layout--animate-pop` class (`scss/_layout.scss`),
 * which is on only for the one transition, so a drag stays instant.
 */
@Injectable()
export class PanelLayoutService {
  private readonly settingsState = inject(SettingsStateService);
  private readonly destroyRef = inject(DestroyRef);

  readonly LEFT_MIN = 180;
  readonly RIGHT_MIN = 150;
  readonly CENTER_MIN = 100;
  /** 2 × 8px dividers. */
  readonly DIVIDER_TOTAL = 16;
  /** A folded side's strip, in px; the `.layout--*-collapsed` rules in each view's SCSS match it. */
  readonly COLLAPSED_WIDTH = 48;
  /** ms of no icon-size changes before a settled panel auto-pops tight. */
  private readonly AUTO_POP_DELAY = 700;
  /** Class-removal timeout for the animated pop; ≥ the SCSS transition so it
   *  always completes before live dragging goes instant again. */
  private readonly AUTO_POP_ANIM_MS = 220;
  /** Animation frames an on-load snap waits for its grid to lay out. */
  private readonly SNAP_POLL_FRAMES = 60;

  private readonly host = signal<PanelLayoutHost | null>(null);
  private readonly mediaType = computed(() => this.host()?.mediaType() ?? '');

  private readonly savedPx: Record<PanelSide, PerMediaTypePref<number | null>> = {
    left: this.settingsState.perMediaType<number | null>('panel_pct_left', this.mediaType, {
      fallback: null,
      coerce: coercePx,
    }),
    right: this.settingsState.perMediaType<number | null>('panel_pct_right', this.mediaType, {
      fallback: null,
      coerce: coercePx,
    }),
  };
  private readonly iconSize: Record<PanelSide, PerMediaTypePref<string>> = {
    left: this.settingsState.perMediaType<string>('grid_icon_size_left', this.mediaType, {
      fallback: 'M',
      coerce: coerceNonEmptyString,
    }),
    right: this.settingsState.perMediaType<string>('grid_icon_size_right', this.mediaType, {
      fallback: 'M',
      coerce: coerceNonEmptyString,
    }),
  };

  /** The left grid's goal column width, which the view hands its left panel. */
  readonly gridGoalWidthLeft = computed(() => iconSizeToGoalWidth(this.iconSize.left.value()));
  private readonly gridGoalWidthRight = computed(() => iconSizeToGoalWidth(this.iconSize.right.value()));

  /** Each side's open width: what the divider set, kept while the side is folded. */
  readonly leftWidth = signal(260);
  readonly rightWidth = signal(300);
  readonly leftCollapsed = computed(() => this.host()?.leftCollapsed() ?? false);
  readonly rightCollapsed = computed(() => this.host()?.rightCollapsed() ?? false);
  /** The width each side takes in the grid: its strip's while folded. */
  readonly leftExtent = computed(() => (this.leftCollapsed() ? this.COLLAPSED_WIDTH : this.leftWidth()));
  readonly rightExtent = computed(() => (this.rightCollapsed() ? this.COLLAPSED_WIDTH : this.rightWidth()));
  /** The least width each divider can drag to: a folded side's starts at its strip. */
  readonly leftMin = computed(() => (this.leftCollapsed() ? this.COLLAPSED_WIDTH : this.LEFT_MIN));
  readonly rightMin = computed(() => (this.rightCollapsed() ? this.COLLAPSED_WIDTH : this.RIGHT_MIN));

  /** The saved widths last applied, so a re-run that changed none of them
   *  leaves the widths alone (a pop may already have moved them). */
  private applied: { type: string; left: number | null; right: number | null } | null = null;
  /** Armed on entry and on each pair reload; paid once the medias land. */
  private snapOnLoadArmed = false;
  /** A side's snap that found no grid to measure, still owed until its grid mounts (#4347). */
  private readonly snapOwed: Record<PanelSide, boolean> = { left: false, right: false };
  /** Pending animation-frame ids for each side's on-load snap poll. */
  private readonly snapFrames: Record<PanelSide, number | null> = { left: null, right: null };
  /** Media type the goal-width baselines below belong to. A change here is a
   *  media-type switch, not a resize, so it re-baselines without popping. */
  private baselineType = '';
  /** Last grid goal width seen per side; null until a baseline is captured. */
  private readonly lastGoalWidth: Record<PanelSide, number | null> = { left: null, right: null };
  private readonly popTimers: Record<PanelSide, ReturnType<typeof setTimeout> | null> = { left: null, right: null };
  private animateTimer: ReturnType<typeof setTimeout> | null = null;

  constructor() {
    // The saved widths and the icon sizes, for the active media type. They
    // change when settings land, on a media-type switch, and when a width or a
    // size is saved; the same media type with a new icon size is the auto-pop.
    effect(() => {
      const type = this.mediaType();
      const left = this.savedPx.left.value();
      const right = this.savedPx.right.value();
      const goal = { left: this.gridGoalWidthLeft(), right: this.gridGoalWidthRight() };
      untracked(() => {
        if (!type) return;
        if (type !== this.baselineType) {
          this.settleMediaType();
          return;
        }
        const applied = this.applied;
        if (!applied || applied.type !== type || applied.left !== left || applied.right !== right) {
          this.applySaved();
        }
        for (const side of SIDES) this.maybeScheduleAutoPop(side, goal[side]);
      });
    });

    // Pay a snap that found no grid, once that side is open with its grid
    // mounted. Train's first view opens on Autopilot, which has no grid
    // (#4347); a folded side has none; and Tune's right has one on Review only.
    for (const side of SIDES) {
      effect(() => {
        const host = this.host();
        const grid = host ? (side === 'left' ? host.leftGrid() : host.rightGrid()) : null;
        const open = !this.collapsed(side);
        untracked(() => {
          if (grid && open && this.snapOwed[side] && this.snapFrames[side] === null) this.snapWhenGridReady(side);
        });
      });
    }

    this.destroyRef.onDestroy(() => {
      for (const side of SIDES) this.cancelAutoPop(side);
      this.cancelSnapOnLoad();
      if (this.animateTimer) clearTimeout(this.animateTimer);
    });
  }

  /** Hand over the view's layout, folds and media type. Call once, from the view's constructor. */
  attach(host: PanelLayoutHost): void {
    this.host.set(host);
  }

  /** Write the opening widths to the layout and arm the on-load snap. Call from
   *  `ngOnInit`, once the layout element exists. */
  start(): void {
    for (const side of SIDES) this.writeWidth(side, this.width(side)());
    this.armSnapOnLoad();
  }

  /** Snap both panels tight once the next medias land (a pair reload). */
  armSnapOnLoad(): void {
    this.snapOnLoadArmed = true;
  }

  /**
   * The medias have landed. Call after setting the view's media type from them.
   * A new media type restores its saved widths first, then an armed on-load
   * snap runs. The order matters: a snap run before the restore would be
   * overwritten by it.
   */
  onMediasLoaded(): void {
    const type = this.mediaType();
    if (type && type !== this.baselineType) this.settleMediaType();
    if (this.snapOnLoadArmed) {
      this.snapOnLoadArmed = false;
      for (const side of SIDES) this.snapWhenGridReady(side);
    }
  }

  // --- Divider drag ---

  /** `vtPanelResize`'s `(widthChange)`: every mousemove of a drag. */
  onWidthChange(side: PanelSide, width: number): void {
    // Grabbing the divider supersedes any pending icon-size auto-pop.
    this.cancelAutoPop(side);
    if (!this.dragOpens(side, width)) return;
    this.setWidth(side, width);
  }

  /** `vtPanelResize`'s `(resizeEnd)`: the release, which pops the panel tight and saves it. */
  onResizeEnd(side: PanelSide, width: number): void {
    this.cancelAutoPop(side);
    // Released before the drag opened a folded side: nothing moved.
    if (this.collapsed(side)) return;
    this.setWidth(side, width);
    this.popTight(side);
  }

  /** A folded side's divider does nothing until it is dragged out past the
   *  panel's minimum, which opens the side there. False while it stays folded. */
  private dragOpens(side: PanelSide, width: number): boolean {
    if (!this.collapsed(side)) return true;
    if (width < this.min(side)) return false;
    this.host()?.open(side);
    return true;
  }

  // --- Pop tight ---

  /** Snap one panel down to the minimum width that still shows its current grid
   *  column count, then clamp and save. Shared by the drag release, the
   *  icon-size auto-pop and the on-load snap. The release and the auto-pop
   *  animate, so every pop looks the same. The on-load snap does not, so the
   *  panel opens tight rather than visibly shrinking. With no grid to measure
   *  the snap is owed, and the width is still saved, so a release always
   *  records where the user left the divider. */
  private popTight(side: PanelSide, animate = true): void {
    const layout = this.layout();
    const panelEl = layout?.querySelector<HTMLElement>(PANEL_SELECTOR[side]) ?? null;
    const current = this.width(side)();
    const snapped = panelEl ? snapPanelWidthToGridColumns(panelEl, current) : null;
    this.snapOwed[side] = snapped === null;
    if (snapped !== null && layout) {
      const clamped = this.clamp(side, snapped, layout.getBoundingClientRect().width);
      if (clamped !== current) {
        if (animate) this.animatePop();
        this.setWidth(side, clamped);
      }
    }
    this.savedPx[side].set(this.width(side)())?.subscribe();
  }

  /** Enable the grid-template-columns transition for one pop, then strip it
   *  so live divider dragging stays instant. The views also call it to
   *  animate a side's fold. */
  animatePop(): void {
    const layout = this.layout();
    if (!layout) return;
    layout.classList.add('layout--animate-pop');
    if (this.animateTimer) clearTimeout(this.animateTimer);
    this.animateTimer = setTimeout(() => {
      layout.classList.remove('layout--animate-pop');
      this.animateTimer = null;
    }, this.AUTO_POP_ANIM_MS);
  }

  // --- Snap on load ---

  /** Snap `side` tight once its grid has laid out. `snapPanelWidthToGridColumns`
   *  needs the panel at its applied width with a real `--grid-goal-width` and a
   *  nonzero client width; on first open those land a frame or two after the
   *  medias arrive, so poll a bounded number of animation frames until it can
   *  read a column count, then snap without animating. A folded side has no
   *  grid to wait for, and a poll that runs out finds none: either way the
   *  snap is owed, for the grid's mount to pay. */
  private snapWhenGridReady(side: PanelSide, attempt = 0): void {
    // A fresh snap supersedes a poll still waiting from an earlier one.
    const pending = this.snapFrames[side];
    if (attempt === 0 && pending !== null) cancelAnimationFrame(pending);
    this.snapFrames[side] = null;
    if (this.collapsed(side)) {
      this.snapOwed[side] = true;
      return;
    }
    const panelEl = this.layout()?.querySelector<HTMLElement>(PANEL_SELECTOR[side]) ?? null;
    if (panelEl && snapPanelWidthToGridColumns(panelEl, this.width(side)()) !== null) {
      this.popTight(side, false);
      return;
    }
    if (attempt >= this.SNAP_POLL_FRAMES) {
      this.snapOwed[side] = true;
      return;
    }
    this.snapFrames[side] = requestAnimationFrame(() => this.snapWhenGridReady(side, attempt + 1));
  }

  private cancelSnapOnLoad(): void {
    for (const side of SIDES) {
      const frame = this.snapFrames[side];
      if (frame !== null) cancelAnimationFrame(frame);
      this.snapFrames[side] = null;
    }
  }

  // --- Icon-size auto-pop ---

  /** Restore the new media type's widths, and take its goal widths as the
   *  no-pop baseline, dropping any pending pops. */
  private settleMediaType(): void {
    this.applySaved();
    this.baselineType = this.mediaType();
    this.lastGoalWidth.left = this.gridGoalWidthLeft();
    this.lastGoalWidth.right = this.gridGoalWidthRight();
    for (const side of SIDES) this.cancelAutoPop(side);
  }

  /** Compare the new goal width against the baseline for `side`; if it changed
   *  (a real icon-size change, not the first observation), debounce a re-pop.
   *  The debounce coalesces a flurry of size changes ("up, up, no, down") into
   *  one pop, instead of lunging narrower on every click. */
  private maybeScheduleAutoPop(side: PanelSide, goalWidth: number): void {
    const last = this.lastGoalWidth[side];
    this.lastGoalWidth[side] = goalWidth;
    if (last === null || last === goalWidth) return;
    this.cancelAutoPop(side);
    this.popTimers[side] = setTimeout(() => {
      this.popTimers[side] = null;
      this.popTight(side);
    }, this.AUTO_POP_DELAY);
  }

  private cancelAutoPop(side: PanelSide): void {
    const timer = this.popTimers[side];
    if (timer) clearTimeout(timer);
    this.popTimers[side] = null;
  }

  // --- Saved widths ---

  /** Apply the widths saved for the active media type, clamped to the layout. */
  private applySaved(): void {
    const left = this.savedPx.left.value();
    const right = this.savedPx.right.value();
    this.applied = { type: this.mediaType(), left, right };
    const layout = this.layout();
    if (!layout) return;
    const layoutWidth = layout.getBoundingClientRect().width || 1200;
    if (left != null) this.setWidth('left', this.clamp('left', left, layoutWidth));
    if (right != null) this.setWidth('right', this.clamp('right', right, layoutWidth));
  }

  // --- Helpers ---

  private layout(): HTMLElement | null {
    return this.host()?.layout() ?? null;
  }

  private width(side: PanelSide): WritableSignal<number> {
    return side === 'left' ? this.leftWidth : this.rightWidth;
  }

  private collapsed(side: PanelSide): boolean {
    return side === 'left' ? this.leftCollapsed() : this.rightCollapsed();
  }

  private min(side: PanelSide): number {
    return side === 'left' ? this.LEFT_MIN : this.RIGHT_MIN;
  }

  /** Clamp an open width between the side's minimum and the room the centre
   *  and the other side leave it. */
  private clamp(side: PanelSide, width: number, layoutWidth: number): number {
    const other = side === 'left' ? this.rightExtent() : this.leftExtent();
    const max = layoutWidth - this.DIVIDER_TOTAL - this.CENTER_MIN - other;
    return Math.max(this.min(side), Math.min(max, width));
  }

  private setWidth(side: PanelSide, width: number): void {
    this.width(side).set(width);
    this.writeWidth(side, width);
  }

  private writeWidth(side: PanelSide, width: number): void {
    this.layout()?.style.setProperty(`--${side}-width`, `${width}px`);
  }
}
