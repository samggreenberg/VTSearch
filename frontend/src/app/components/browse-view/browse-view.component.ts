import { HttpContext, HttpErrorResponse } from '@angular/common/http';
import { ChangeDetectionStrategy, Component, computed, DestroyRef, effect, ElementRef, HostListener, inject, NgZone, OnDestroy, OnInit, signal, untracked, viewChild } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { ReplaySubject } from 'rxjs';
import { CommonModule } from '@angular/common';
import { ActivatedRoute, Router } from '@angular/router';
import { PEOPLE_MEDIA_TYPE } from '../../utils/people';
import {
  BrowseCanvasComponent,
  BrowseContextMenuEvent,
  HexHoverEvent,
  type ThumbProgress,
} from '../browse-canvas/browse-canvas.component';
import type { BrowseGraphicsMode } from '../browse-canvas/render-perf';
import { BrowseHoverPreviewComponent } from '../browse-hover-preview/browse-hover-preview.component';
import type { NowPlaying } from '../../utils/browse-audio-audition';
import { BrowseBinPopupComponent } from '../browse-bin-popup/browse-bin-popup.component';
import { BrowseLegendComponent } from '../browse-legend/browse-legend.component';
import { BrowseSelectionPanelComponent } from '../browse-selection-panel/browse-selection-panel.component';
import { BrowseMinimapComponent } from '../browse-minimap/browse-minimap.component';
import { ProgressBarComponent } from '../progress-bar/progress-bar.component';
import { IconComponent } from '../icon/icon.component';
import { NoFocusStealDirective } from '../../directives/no-focus-steal.directive';
import { ProjectionApiService } from '../../services/projection-api.service';
import { pollUntil, type PollHandle, type PollStep } from '../../services/poll-until';
import { TileCacheService } from '../../services/tile-cache.service';
import { ActiveContextService } from '../../services/active-context.service';
import { PairRecoveryService } from '../../services/pair-recovery.service';
import { DetectorsRegistryApiService } from '../../services/detectors-registry-api.service';
import { SettingsStateService } from '../../services/settings-state.service';
import { BrowseViewportService } from '../../services/browse-viewport.service';
import { BrowseSelectionService } from '../../services/browse-selection.service';
import { AutoFindService } from '../../services/autofind.service';
import {
  BrowseSubsetService,
  runBrowseDetectors,
  runBrowseIds,
  runBrowseSidesParam,
  type RunBrowseSides,
} from '../../services/browse-subset.service';
import { DetectorsFindApiService } from '../../services/detectors-find-api.service';
import { ContextBarService, type ContextBarPin } from '../../services/context-bar.service';
import { notchParam } from '../../utils/results-notch';
import { SKIP_ERROR_TOAST } from '../../interceptors/error.interceptor';
import { MediasApiService } from '../../services/medias-api.service';
import { VtDialogService } from '../../services/dialog.service';
import { ToastService } from '../../services/toast.service';
import { MediaTypeCapabilityService } from '../../services/media-type-capability.service';
import { SourcePhotoService } from '../../services/source-photo.service';
import { SourcePhotoModalComponent } from '../modals/source-photo-modal/source-photo-modal.component';
import { ToastyHintComponent } from '../toasty-hint/toasty-hint.component';
import { HintsService, type FeatureId } from '../../services/hints.service';
import { datasetMediaWords } from '../../utils/media-words';
import {
  BROWSE_COLORMAP_IDS,
  DEFAULT_THUMBNAIL_BORDER,
  MAX_THUMBNAIL_BORDER,
  type BrowseColormapId,
} from '../browse-canvas/hex-render.util';
import { readyLayout, type ProjectionMeta, type RegionLabel } from '../../models/projection.models';
import { snapPanelWidthToGridColumns } from '../../utils/grid-icon-size';
import { formatEta, progressBarState } from '../../utils/format-progress';
import { shortcutsBlocked } from '../../utils/keyboard-shortcuts';
import type { AppSettings } from '../../generated/api-client/models/app-settings';
import { apiErrorMessage } from '../../utils/api-error';

/** One of the named on-canvas thumbnail sizes (see
 *  {@link BrowseViewComponent.ICON_SIZES}); the form the size is persisted in. */
type BrowseIconSize = (typeof BrowseViewComponent.ICON_SIZES)[number];

/** The id prefix of a detector-positives map (`/browse/__detpos__<detectorId>`). */
const POSITIVES_PREFIX = '__detpos__';

/**
 * The top bar's detector half on a Find run's map: the run's detectors, by
 * name, "Multiple" for several. "N/A" while they are unknown, which is only
 * until a rebuilt map's run arrives, or for good if that run is gone and the
 * map shows nothing.
 */
function findRunPin(detectors: string[]): ContextBarPin {
  if (detectors.length === 0) return { kind: 'none', why: 'No Find results are on this map' };
  return {
    kind: 'label',
    label: detectors.length === 1 ? detectors[0] : 'Multiple',
    why: `Find results of ${detectors.join(', ')}`,
  };
}

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-browse-view',
  standalone: true,
  imports: [
    CommonModule,
    BrowseCanvasComponent,
    BrowseHoverPreviewComponent,
    BrowseLegendComponent,
    BrowseSelectionPanelComponent,
    BrowseMinimapComponent,
    ProgressBarComponent,
    IconComponent,
    BrowseBinPopupComponent,
    NoFocusStealDirective,
    SourcePhotoModalComponent,
    ToastyHintComponent,
  ],
  // Scoped per browse view so the canvas, its minimap, and the selection panel
  // share one viewport channel and one selection set without leaking across
  // other instances of the view.
  providers: [BrowseViewportService, BrowseSelectionService],
  templateUrl: './browse-view.component.html',
  styleUrl: './browse-view.component.scss',
})
export class BrowseViewComponent implements OnInit, OnDestroy {
  private projectionApi = inject(ProjectionApiService);
  private tileCache = inject(TileCacheService);
  private activeContext = inject(ActiveContextService);
  private pairRecovery = inject(PairRecoveryService);
  private detectorsRegistryApi = inject(DetectorsRegistryApiService);
  private settingsState = inject(SettingsStateService);
  private route = inject(ActivatedRoute);
  private router = inject(Router);
  private browseSubset = inject(BrowseSubsetService);
  private autofind = inject(AutoFindService);
  private findApi = inject(DetectorsFindApiService);
  private contextBar = inject(ContextBarService);
  private selection = inject(BrowseSelectionService);
  private mediasApi = inject(MediasApiService);
  private dialog = inject(VtDialogService);
  private toast = inject(ToastService);
  private mediaTypeCaps = inject(MediaTypeCapabilityService);
  private hints = inject(HintsService);
  private ngZone = inject(NgZone);
  /** Show in photo (#4750), opened from the bin details or the selection panel
   *  on a face dataset; the overlay renders here, over the map. */
  readonly sourcePhoto = inject(SourcePhotoService);

  private readonly canvas = viewChild(BrowseCanvasComponent);
  /** The active bin-details popup — the docked panel or the floating window,
   *  whichever is mounted (they're mutually exclusive). Used to snap the details
   *  divider tight to its grid columns on release. */
  private readonly binPopup = viewChild(BrowseBinPopupComponent);
  /** The 3-column grid (canvas | divider | side panel); the divider drag
   *  measures against its box. Only present in the ``ready`` state. */
  private readonly content = viewChild<ElementRef<HTMLElement>>('content');

  readonly meta = signal<ProjectionMeta | null>(null);
  /** The meta's built layout, which the canvas and minimap draw; null until one is ready. */
  readonly layout = computed(() => readyLayout(this.meta()));
  // Written from raw/async callbacks (the projection meta subscribe, the
  // build poller, settings effect), so a signal so those writes repaint the
  // canvas/minimap inputs and the info row under zoneless.
  readonly mediaType = signal('');
  /**
   * Preview-audio volume (0–1) for the Browse view's hover/bin-popup playback,
   * seeded from and written back to the shared ``volume`` setting so it stays in
   * lockstep with the Find view's player. Only surfaced (as a toolbar mute +
   * slider) for audio datasets — the only media type Browse plays sound for.
   */
  readonly volume = signal(1);
  /** Last non-zero level, so the mute toggle can restore where the user was. */
  private preMuteVolume = 1;
  hoverEvent: HexHoverEvent | null = null;
  /** The clip currently auditioning from a canvas-bin or bin-popup hover, or
   *  ``null`` when silent. Drives the top-left now-playing waveform. */
  readonly nowPlaying = signal<NowPlaying | null>(null);
  /**
   * Top of the density scale for the legend: the densest cell currently in
   * view, pushed up from the canvas. The legend labels the yellow end with it.
   */
  densityMax = 1;
  readonly status = signal<'loading' | 'building' | 'ready' | 'error' | 'done'>('loading');
  /**
   * Whether the canvas content is uncovered. The canvas is mounted (so it can
   * lay out and fetch) as soon as {@link status} is ``ready``, but a cover stays
   * over it until the canvas signals its opening view is fully painted — the
   * fit ran and the top view's thumbnails decoded — so the user is shown the
   * finished view instead of a thumbnail-less grid that then fills in. Reset to
   * ``false`` each time a *fresh* canvas mounts (see {@link enterReady}); an
   * in-place refresh of an already-ready canvas leaves it untouched.
   */
  readonly revealed = signal(false);
  /**
   * Thumbnails on screen that have landed, out of how many are on screen, as
   * the canvas last reported them (#5636). The map is uncovered before its
   * thumbnails arrive, painting each bin flat grey until its image lands; this
   * drives the bar that says how many are still coming.
   */
  readonly thumbProgress = signal<ThumbProgress>({ loaded: 0, total: 0 });
  /** Whether some thumbnail on screen is still loading. */
  readonly thumbsLoading = computed(() => {
    const { loaded, total } = this.thumbProgress();
    return loaded < total;
  });
  /**
   * Whether the thumbnail bar is up. It follows {@link thumbsLoading}, but
   * comes up only once loading has run for {@link THUMB_BAR_DELAY_MS}, so a pan
   * whose few new thumbnails land at once never flashes it; it goes down the
   * moment the last one lands.
   */
  readonly thumbBarShown = signal(false);
  /** Whether the canvas's opening load is over; until then the minimap holds
   *  its tile fetch (see {@link BrowseCanvasComponent.openingViewSettled}). */
  readonly openingViewSettled = signal(false);
  private static readonly THUMB_BAR_DELAY_MS = 300;
  private thumbBarTimer: ReturnType<typeof setTimeout> | null = null;
  readonly errorMessage = signal('');
  readonly buildProgress = signal(0);
  readonly buildTotal = signal(0);
  readonly buildMessage = signal('');
  /** Whole-job build position: which coarse phase (arranging → tiling →
   *  naming regions) is running, and the stitched 0..1 fraction across all of
   *  them, both reported by the projection meta. */
  readonly buildStep = signal<number | null>(null);
  readonly buildTotalSteps = signal<number | null>(null);
  readonly buildOverall = signal<number | null>(null);
  /** Whole-job fraction where the running phase's slice ends; with the overall
   *  parked at the slice floor during the count-less UMAP fit, the pair bounds
   *  the bar's shimmer zone. See ProgressEvent.overall_step_end. */
  readonly buildStepEnd = signal<number | null>(null);
  /** Seconds the server estimates are left in the whole build, or ``null``
   *  while it declines to guess. The tracker withholds one for the first few
   *  seconds and throughout a count-less phase, so empty is the normal opening
   *  state rather than a failure; see {@link buildEtaText}. */
  readonly buildEta = signal<number | null>(null);

  /** `<vt-progress-bar>` inputs for the build state, preferring the whole-job
   *  ``overall`` fraction so the bar fills once across the build rather than
   *  restarting at each phase. */
  readonly buildBar = computed(() =>
    progressBarState({
      current: this.buildProgress(),
      total: this.buildTotal(),
      overall: this.buildOverall(),
      overall_step_end: this.buildStepEnd(),
    }),
  );

  /**
   * The remaining-time estimate for the line beside the count, e.g.
   * ``"About 10 min left"``. Rendered through the shared `formatEta` and never
   * re-rounded here: the server already snaps the figure to a coarse sticky
   * ladder so every consumer displays the same one. Empty string when there is
   * no estimate, which the template drops.
   */
  readonly buildEtaText = computed(() => formatEta(this.buildEta()));

  /** Phase line under the bar: `"Step 2 of 3 · building pyramid"`. */
  readonly buildDetail = computed(() => {
    const step = this.buildStep();
    const totalSteps = this.buildTotalSteps();
    const phase = step != null && totalSteps != null && totalSteps > 1 ? `Step ${step} of ${totalSteps}` : '';
    return [phase, this.buildMessage()].filter(Boolean).join(' · ');
  });

  /**
   * Discrete thumbnail-size multipliers, one per named icon size (XS…XL),
   * applied to the canvas's default target bin radius. ``M`` (index 2, scale 1)
   * is the default. The bigger/smaller buttons step through these and the
   * Settings → Browse Map tab picks one by name. Growing the size makes the *same
   * bins* use more pixels (the view zooms in lock-step, so the binning — which
   * vectors land in a hex — is unchanged); it is not the "Zoom" control, which
   * instead re-bins a smaller region more finely. The persisted per-media value
   * is the size *label* (see {@link ICON_SIZES}), not the multiplier.
   */
  private readonly HEX_SCALES = [0.5, 0.75, 1, 1.6, 2.5, 4, 6.25, 10, 16];
  /** Named icon sizes, index-aligned with {@link HEX_SCALES}. The top steps
   * (4XL/5XL) render a cell close to the full media, so some users use them to
   * inspect (essentially) the whole image rather than a thumbnail. */
  static readonly ICON_SIZES = ['XS', 'S', 'M', 'L', 'XL', '2XL', '3XL', '4XL', '5XL'] as const;
  readonly hexScaleIndex = signal(2);

  /**
   * Density colormap preset for the flat (non-thumbnail) shading, mirrored
   * from the per-media ``browse_colormap`` setting and passed to the canvas
   * and minimap. ``auto`` follows the theme (Ocean in light, Heat in dark).
   */
  readonly colormap = signal<BrowseColormapId>('auto');

  /**
   * Width (CSS px) of the colormap-coloured border drawn around multi-item
   * pile thumbnails, mirrored from the per-media ``browse_thumbnail_border``
   * setting and passed to the canvas. Only image/video datasets paint
   * thumbnails, so it has no visible effect for other media types.
   */
  readonly thumbnailBorder = signal(DEFAULT_THUMBNAIL_BORDER);

  /** Last settings snapshot, kept so per-media browser prefs can be
   *  re-resolved when the active media type becomes known after load, and so a
   *  refetch's momentary ``null`` can't reset them to defaults. Read-only: the
   *  per-media dicts below are read through {@link SettingsStateService.perMediaType},
   *  never out of this object. */
  private lastSettings: AppSettings | null = null;

  /**
   * The per-media browser preferences, each bound to {@link mediaType} through
   * `SettingsStateService.perMediaType` so the read, the coerce and the
   * merge-preserving write all live in one place instead of being spelled out
   * at every site (issue #3447).
   *
   * They are read imperatively from {@link applyBrowsePrefsForMediaType} rather
   * than bound in the template, because applying one of them is not a pure
   * repaint: the icon size also re-seeds the canvas's overview granularity.
   * Keeping that orchestration where it already was leaves the canvas's reframe
   * timing untouched; only the plumbing underneath moved.
   */
  private readonly colormapPref = this.settingsState.perMediaType<BrowseColormapId>(
    'browse_colormap',
    this.mediaType,
    {
      fallback: 'auto',
      coerce: (raw) =>
        (BROWSE_COLORMAP_IDS as readonly unknown[]).includes(raw)
          ? (raw as BrowseColormapId)
          : undefined,
    },
  );
  private readonly iconSizePref = this.settingsState.perMediaType<BrowseIconSize>(
    'browse_icon_size',
    this.mediaType,
    {
      fallback: 'M',
      coerce: (raw) =>
        (BrowseViewComponent.ICON_SIZES as readonly unknown[]).includes(raw)
          ? (raw as BrowseIconSize)
          : undefined,
    },
  );
  private readonly thumbnailBorderPref = this.settingsState.perMediaType<number>(
    'browse_thumbnail_border',
    this.mediaType,
    {
      fallback: DEFAULT_THUMBNAIL_BORDER,
      coerce: (raw) =>
        typeof raw === 'number' && Number.isFinite(raw)
          ? Math.max(0, Math.min(MAX_THUMBNAIL_BORDER, raw))
          : undefined,
    },
  );
  private readonly zoomsPerLevelPref = this.settingsState.perMediaType<number>(
    'browse_mouse_zooms_per_level',
    this.mediaType,
    {
      fallback: 2,
      coerce: (raw) =>
        typeof raw === 'number' && Number.isFinite(raw)
          ? Math.max(1, Math.min(3, Math.round(raw)))
          : undefined,
    },
  );
  private readonly signpostsPref = this.settingsState.perMediaType<boolean>(
    'browse_signposts',
    this.mediaType,
    { fallback: true, coerce: (raw) => (typeof raw === 'boolean' ? raw : undefined) },
  );
  private readonly binDetailsDockedPref = this.settingsState.perMediaType<boolean>(
    'bin_details_docked',
    this.mediaType,
    { fallback: true, coerce: (raw) => (typeof raw === 'boolean' ? raw : undefined) },
  );

  /**
   * Region-select mode: the GUI parallel to the Shift+drag hotkey. When on, a
   * plain left-drag on the canvas rubber-bands a selection marquee instead of
   * panning. The toolbar button surfaces (and toggles) it so the gesture is
   * discoverable; Shift+drag keeps working whether or not this is on. Not
   * persisted — it's a transient interaction mode, reset on each visit.
   */
  marqueeMode = false;

  /**
   * Whether Shift is currently held. Shift+drag draws a region marquee, so while
   * Shift is down we momentarily engage the region-select affordance — the
   * toolbar button lights up and the canvas cursor switches to a crosshair — the
   * same way holding Shift for region voting previews that mode. Reset on window
   * blur so alt-tabbing away doesn't strand the view in the engaged state.
   */
  readonly shiftHeld = signal(false);
  private keyDownHandler?: (e: KeyboardEvent) => void;
  private keyUpHandler?: (e: KeyboardEvent) => void;
  private blurHandler?: () => void;

  /**
   * Subset mode: browse an ephemeral UMAP fit over just a handful of media
   * (the positives of a Tune session, or a Find run's listed results) instead
   * of the full dataset. Set from the `?subset=1` query param plus a handoff
   * from {@link BrowseSubsetService}, or, for a Find run's results opened
   * without one, from the run itself (see {@link recoverRunSubset}).
   * `subsetIds` is kept on the component so re-resolving the projection (e.g.
   * a bin-shape switch) re-sends the same ids without a fresh handoff.
   */
  subset = false;
  subsetIds: number[] = [];
  /**
   * The Find run whose results this subset came from (`?from=results&run=…`,
   * #4615), or `''` for a Tune-view subset. Back reopens those results instead
   * of returning to Tune, and the verify actions are off: they mark votes on
   * the Tune session's detector, and a run's results may span several.
   */
  resultsRunId = '';
  /** Which of that run's rows the map lays out (`&sides=…`). */
  private resultsSides: RunBrowseSides = 'good';
  /** The notch of the Threshold that run's rows were split at (`&notch=…`, #5540); `null` for the run's own. */
  private resultsNotch: number | null = null;

  /** Whether the selection panel offers Verified Good / Verified Bad: only on
   *  a Tune-view subset, whose detector the verdicts are votes for. */
  get canVerify(): boolean {
    return this.subset && !this.resultsRunId;
  }

  /** Where the subset Back button goes, for its label and tooltip. */
  get backTarget(): string {
    return this.resultsRunId ? 'Find Results' : 'Tune';
  }

  /**
   * Toasty's hint on the map (#5360): the first rung of this ladder whose
   * feature the user has never used, on any visit, skipping a rung they hid.
   * Each rung's first use retires it for good and the next takes over. None
   * while the map is loading, building or still under its cover. The
   * thumbnail rung is only for media whose tiles show thumbnails, and the
   * verify rung only for a Tune map, the one whose selection can be verified.
   */
  readonly browseHint = computed<FeatureId | null>(() => {
    if (this.status() !== 'ready' || !this.revealed()) return null;
    const rungs: [FeatureId, boolean][] = [
      ['browse-pan-zoom', true],
      ['browse-thumbnail-size', this.mediaTypeCaps.usesThumbnails(this.mediaType())],
      ['browse-tile-details', true],
      ['browse-select', true],
      ['browse-verify', this.canVerify],
    ];
    const rung = rungs.find(([id, applies]) => applies && !this.hints.hasUsed(id) && this.hints.isShown(id));
    return rung?.[0] ?? null;
  });

  /** What the map shows, in the pan-zoom hint's words ("images", …). */
  readonly hintMedia = computed(() => datasetMediaWords(this.mediaType()));

  /** What to tell a user whose Tune subset handoff is gone (e.g. after a
   *  reload). A Find run's map is rebuilt from the run instead. */
  private readonly expiredMessage = 'This map has expired. Re-run Tune and click Browse to rebuild it.';

  /**
   * Width (CSS px) of the docked side panel (selection list + legend +
   * overview minimap), mirrored from the ``browse_panel_width`` setting and
   * driven by the draggable divider between the canvas and the panel.
   */
  readonly panelWidth = signal(300);
  /** Clamp + divider geometry, mirroring the Find view's panel dividers. */
  /** Absolute smallest the panel may become, used before the panel's content
   *  has laid out (so {@link panelMin} can't measure yet) and as a hard floor
   *  under the dynamic, content-derived minimum. */
  private static readonly PANEL_FLOOR = 96;
  private static readonly PANEL_MAX = 800;
  private static readonly CANVAS_MIN = 200;
  private static readonly DIVIDER_WIDTH = 8;
  /** Once the saved width has been applied to the live panel, the panel width
   *  is owned by the user's divider drags: later settings pushes (our own save
   *  round-trip, an unrelated per-media pref change, …) must not reset it, or
   *  the panel "pops back" to the stored width right after a drag. */
  private panelWidthInitialized = false;
  private dragging = false;

  /**
   * Docked bin-details mode for the active media type, mirrored from the
   * per-media ``bin_details_docked`` setting. When on (the default for a
   * media type with no saved choice), the bin details render as a persistent
   * left panel (large item + metadata on top, member grid below) instead of
   * the floating right-click popup; the panel doubles as the audio
   * now-playing display, replacing the toolbar's small waveform widget.
   * Flipped by the dock button on the floating window and the pop-out button
   * on the panel, both of which persist the choice.
   */
  readonly detailsDocked = signal(true);

  /**
   * Whether the user has dismissed the (docked) details panel for now. The
   * panel's X clears the bin it's showing; pressed again on an already-empty
   * panel it hides the panel altogether, handing its width back to the canvas.
   * Right-clicking a bin brings the panel straight back with that bin in it
   * (see {@link onCanvasContextMenu}), so this is a transient, per-visit
   * dismissal rather than a remembered presentation choice — the docked /
   * floating choice stays with {@link detailsDocked}.
   */
  readonly detailsPanelHidden = signal(false);

  /** Whether the docked details panel actually renders: docked *and* not
   *  dismissed. Everything that keys off the panel's presence (the grid
   *  template, the panel element, the toolbar's now-playing waveform the panel
   *  otherwise replaces) reads this rather than {@link detailsDocked}. */
  readonly detailsPanelShown = computed(() => this.detailsDocked() && !this.detailsPanelHidden());

  /**
   * Width (CSS px) of the docked bin-details panel, mirrored from the
   * ``browse_details_panel_width`` setting and driven by the draggable divider
   * between the panel and the canvas.
   */
  readonly detailsPanelWidth = signal(340);
  /** Smallest the details panel may shrink to (matches the backend clamp). */
  private static readonly DETAILS_FLOOR = 220;
  /** Mirrors {@link panelWidthInitialized} for the details panel. */
  private detailsWidthInitialized = false;
  private draggingDetails = false;
  private boundDetailsMove = this.onDetailsMouseMove.bind(this);
  private boundDetailsUp = this.onDetailsMouseUp.bind(this);

  /**
   * True while the docked details panel's *horizontal* row divider (between the
   * focused-item/metadata row and the member grid, inside the panel) is being
   * dragged. That divider resizes the whole panel — the focused item is square,
   * so a taller item means a wider panel — by mapping the vertical drag onto the
   * same {@link detailsPanelWidth} the panel↔canvas divider drives. A signal so
   * the drag-cue class round-trips to the panel under zoneless.
   */
  readonly draggingDetailsRow = signal(false);
  private detailsRowStartY = 0;
  private detailsRowStartWidth = 0;
  private boundDetailsRowMove = this.onDetailsRowMouseMove.bind(this);
  private boundDetailsRowUp = this.onDetailsRowMouseUp.bind(this);
  /** Dynamic minimum snapshotted at drag start, so the per-move handler reuses
   *  it instead of re-measuring the DOM (and thrashing layout) on every move —
   *  the thumbnail size and sort-control width can't change mid-drag anyway. */
  private dragMin = BrowseViewComponent.PANEL_FLOOR;
  private boundPanelMove = this.onPanelMouseMove.bind(this);
  private boundPanelUp = this.onPanelMouseUp.bind(this);

  /**
   * Region signpost labels for the current projection, fetched once per
   * ``projection_id`` (only when the meta advertises ``has_labels``) and passed
   * to the canvas. Empty for datasets with no computed labels — the signpost
   * toggle button disables itself then.
   */
  readonly labels = signal<RegionLabel[]>([]);

  /**
   * Whether the canvas draws the region signposts — mirrored from the
   * per-media ``browse_signposts`` setting (default on) and toggled by the
   * signpost button in the canvas toolbar, which persists the choice back.
   */
  readonly signposts = signal(true);

  /**
   * Canvas rendering effort — the ``browse_graphics`` setting, mirrored here
   * and passed to the canvas. Unlike the other browse prefs this is a single
   * scalar rather than a per-media-type map: it describes the client's
   * rendering capability, not anything about the data. ``auto`` (the default)
   * lets the canvas detect a software-rendering browser for itself.
   */
  readonly graphics = signal<BrowseGraphicsMode>('auto');

  /** The ``projection_id`` the current {@link labels} were fetched for (or
   *  requested for — set before the request so a poll can't double-fetch). */
  private labelsFetchedFor = '';

  /**
   * How many +/- button clicks (and wheel notches) cross one pyramid level —
   * the per-media ``browse_mouse_zooms_per_level`` setting, mirrored here and
   * passed to the canvas so the wheel matches the buttons. A pyramid level spans
   * a full 2x of zoom, so the per-step width factor is ``2 ** (1 / n)``: 1 ⇒ 2x
   * (one click per level), 2 ⇒ √2 (the default, two clicks per level), 3 ⇒ ∛2.
   * Clamped to 1..3; falls back to 2 when unset for the active media type.
   */
  readonly zoomsPerLevel = signal(2);

  /**
   * Per-click zoom step for the on-screen +/- buttons, derived from
   * {@link zoomsPerLevel}. Matches the wheel's per-notch factor so the two
   * gestures stay in lock-step; button zoom anchors at the viewport centre
   * (no cursor to zoom toward).
   */
  private get zoomButtonFactor(): number {
    return Math.pow(2, 1 / this.zoomsPerLevel());
  }

  /** Bin-popup state: open flag, the viewport anchor it opens at, and the
   *  member ids of the bin the user right-clicked. Right-clicking a bin pops a
   *  scrollable list of its items (hear on hover, click to select) instead of an
   *  action menu; right-clicking empty space closes it. */
  contextMenuOpen = false;
  contextMenuX = 0;
  contextMenuY = 0;
  /** Signals, not plain fields: besides the right-click handler they are also
   *  written from the post-verify prune ({@link pruneDetailsPanel}), which runs
   *  in an HTTP subscribe where a plain-field write would never repaint the
   *  details panel under zoneless. */
  readonly contextMembers = signal<number[]>([]);
  /** Representative (centroid) id of the right-clicked bin — the popup opens on
   *  it and scrolls its 1-D member list to it, so the detail view starts on the
   *  same image whose thumbnail the user clicked. */
  readonly contextRepId = signal<number | null>(null);
  /** Canvas bounds the popup clamps inside, so it stays on the canvas rather
   *  than spilling onto the side panel or past the canvas edges. */
  contextBounds: DOMRect | null = null;

  private readonly destroyRef = inject(DestroyRef);
  /** The in-flight build poll, or ``null`` when no build is being watched. */
  private poll: PollHandle | null = null;

  /**
   * Gate for applying the *first* projection meta. Held until the per-media
   * display prefs (cell size, colormap) are known, which needs two async facts:
   * the saved settings and the dataset's media type (those prefs are keyed
   * per-media). Mounting the canvas sooner would fit it at the default ``M``
   * cell size and then re-frame once the saved size arrives — a visible jump.
   * We'd rather hold on the loading spinner until the prefs are in. Once true,
   * later reloads (pair change) go through the normal paths.
   *
   * The gate holds the *fit*, not the request (#5649): the meta is asked for
   * as soon as the view starts ({@link firstMeta}), in parallel with the
   * settings, and the media type comes with it — a meta that has a map to show
   * names its media type, and only a map that is shown needs one. So the wait
   * before the canvas mounts is the slower of the two requests, not their sum
   * plus a dataset-status round trip.
   */
  private initialLoadStarted = false;
  /** Set once {@link startLoad} has run: the subset ids (if any) are in hand
   *  and {@link firstMeta} is out, so the gate may open. */
  private loadStarted = false;
  /**
   * The first projection meta, requested by {@link startLoad} ahead of the
   * gate and replayed to the gated first {@link loadProjection}, which takes
   * it instead of asking again. ``null`` once taken, and dropped (so the gated
   * load asks afresh) when the pair moves or the dataset is reloaded before
   * the gate opens: an answer about the old backend state must not be applied.
   */
  private firstMeta: ReplaySubject<ProjectionMeta> | null = null;

  constructor() {
    effect(() => {
      const settings = this.settingsState.settingsSignal();
      // Also track the settings load error so this effect re-runs (and the
      // gated initial load can proceed with defaults) if settings never load,
      // rather than stranding the view on the loading spinner forever.
      const settingsErrored = this.settingsState.error() != null;
      if (settings) {
        this.lastSettings = settings;
        const vol = settings.volume ?? 1;
        this.volume.set(vol);
        if (vol > 0) this.preMuteVolume = vol;
        if (settings.browse_panel_width != null && !this.panelWidthInitialized) {
          this.panelWidth.set(
            this.clamp(
              settings.browse_panel_width,
              this.panelMin(),
              BrowseViewComponent.PANEL_MAX,
            ),
          );
          this.panelWidthInitialized = true;
        }
        if (settings.browse_details_panel_width != null && !this.detailsWidthInitialized) {
          this.detailsPanelWidth.set(
            this.clamp(
              settings.browse_details_panel_width,
              BrowseViewComponent.DETAILS_FLOOR,
              BrowseViewComponent.PANEL_MAX,
            ),
          );
          this.detailsWidthInitialized = true;
        }
        this.applyBrowsePrefsForMediaType();
      }
      if (settings || settingsErrored) this.maybeStartInitialLoad();
    });
    effect(() => {
      const loading = this.thumbsLoading();
      untracked(() => this.syncThumbBar(loading));
    });
    // Any first selection retires the select hint: a tile clicked or boxed on
    // the canvas, select-all, or an item picked in the bin details.
    effect(() => {
      this.selection.version();
      if (this.selection.size > 0) untracked(() => this.hints.markUsed('browse-select'));
    });
  }

  /** Raise the thumbnail bar after a beat of loading, drop it when done. */
  private syncThumbBar(loading: boolean): void {
    if (!loading) {
      this.clearThumbBarTimer();
      this.thumbBarShown.set(false);
      return;
    }
    if (this.thumbBarShown() || this.thumbBarTimer !== null) return;
    this.thumbBarTimer = setTimeout(() => {
      this.thumbBarTimer = null;
      if (this.thumbsLoading()) this.thumbBarShown.set(true);
    }, BrowseViewComponent.THUMB_BAR_DELAY_MS);
  }

  private clearThumbBarTimer(): void {
    if (this.thumbBarTimer === null) return;
    clearTimeout(this.thumbBarTimer);
    this.thumbBarTimer = null;
  }

  /** The canvas's opening load is over: let the minimap fetch its tiles. */
  onOpeningViewSettled(): void {
    this.openingViewSettled.set(true);
  }

  /** The canvas re-tallied the thumbnails on screen. */
  onThumbProgress(progress: ThumbProgress): void {
    this.thumbProgress.set(progress);
  }

  /** The user moved the map (see {@link BrowseCanvasComponent.navigated}). */
  onNavigated(): void {
    this.hints.markUsed('browse-pan-zoom');
  }

  /**
   * Start the first projection load once — but only when the saved settings
   * are in (or their load has failed), so the per-media display prefs are
   * applied before the canvas fits. The media type they are keyed on arrives
   * with the meta itself, which this load takes from {@link firstMeta}: it has
   * been in flight since {@link startLoad}. See {@link initialLoadStarted}.
   */
  private maybeStartInitialLoad(): void {
    if (this.initialLoadStarted || !this.loadStarted) return;
    const settingsIn = this.lastSettings != null || this.settingsState.error() != null;
    if (!settingsIn) return;
    this.initialLoadStarted = true;
    this.loadProjection();
  }

  ngOnInit(): void {
    this.setupShiftListeners();
    this.settingsState.load();
    // Data-drive the thumbnail-type set (bin shape, grayscale pinning, per-item
    // thumbnails in the popup/selection panel) from the served has_thumbnail.
    this.mediaTypeCaps.ensureLoaded();

    // Subset mode: the Find view handed off a set of positive ids to project
    // on their own. Detect it from the query param + the in-memory handoff.
    const query = this.route.snapshot.queryParamMap;
    this.subset = query.get('subset') === '1';
    this.resultsRunId = (this.subset && query.get('from') === 'results' && query.get('run')) || '';
    this.resultsSides = runBrowseSidesParam(query.get('sides'));
    this.resultsNotch = notchParam(query.get('notch'));
    if (this.subset) {
      const handoff = this.browseSubset.take();
      this.pinContextBar(handoff?.detectors ?? []);
      if (handoff && handoff.ids.length > 0) {
        this.subsetIds = handoff.ids;
      } else if (this.resultsRunId) {
        // No handoff, but the URL names the Find run: a reload, a new tab, or
        // a link someone was sent (#5129). Its ids come from the run.
        this.recoverRunSubset();
        return;
      } else {
        // No handoff (e.g. a hard reload): the ephemeral subset is gone.
        this.status.set('error');
        this.errorMessage.set(this.expiredMessage);
        return;
      }
    } else {
      this.pinContextBar();
    }
    this.startLoad();
  }

  /**
   * Tell the top bar what this map shows, where the active pair would mislead
   * (#5734). A map of the dataset alone uses no detector, whichever is active;
   * a detector's positives use no dataset; a Find run's results are its own
   * detectors' (*detectors*, by name). A Tune map's detector is the active one,
   * the Tune session's, so it pins nothing.
   */
  private pinContextBar(detectors: string[] = []): void {
    const datasetId = this.routeDatasetId();
    if (datasetId.startsWith(POSITIVES_PREFIX)) {
      const detectorId = datasetId.slice(POSITIVES_PREFIX.length);
      this.contextBar.pin(
        {
          dataset: {
            kind: 'label',
            label: 'Positives',
            why: "This detector's positive labels, from whichever datasets they came: no one dataset is in use",
          },
          detector: { kind: 'ids', ids: [detectorId], why: 'The detector whose positives this map shows' },
        },
        this.destroyRef,
      );
    } else if (this.resultsRunId) {
      this.contextBar.pin({ detector: findRunPin(detectors) }, this.destroyRef);
    } else if (!this.subset) {
      this.contextBar.pin(
        { detector: { kind: 'none', why: 'Browse shows the dataset alone: no detector is in use' } },
        this.destroyRef,
      );
    }
  }

  /**
   * Rebuild a Find run's map without the in-memory handoff: fetch the run
   * the URL names and lay out its listed rows, the set its results dialog's
   * Browse button lays out. The server keeps only its most recent runs, none
   * from before a restart, and shows each only to the user who ran it, so
   * past those the view says the results are gone.
   */
  private recoverRunSubset(): void {
    const datasetId = this.route.snapshot.paramMap.get('datasetId') || '';
    // A 404 is not a failed request but a gone run, said below instead.
    const context = new HttpContext().set(SKIP_ERROR_TOAST, true);
    this.findApi
      .getAutofindRun(this.resultsRunId, context)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (run) => {
          // The dialog browses a run on its own dataset, so another dataset
          // in the URL can only be a hand-edited link: lay out nothing.
          const ids = run.dataset_id === datasetId ? runBrowseIds(run, this.resultsSides, this.resultsNotch) : [];
          if (ids.length === 0) {
            this.status.set('error');
            this.errorMessage.set('These Find results list no items on this dataset to browse.');
            return;
          }
          this.subsetIds = ids;
          this.pinContextBar(runBrowseDetectors(run, this.resultsSides, this.resultsNotch));
          this.startLoad();
        },
        error: (err) => {
          this.status.set('error');
          this.errorMessage.set(
            err instanceof HttpErrorResponse && err.status === 404
              ? 'These Find results are no longer available: the server keeps only its most ' +
                  'recent runs, none from before a restart, and shows each only to the user who ' +
                  'ran it. Run Find again and click Browse to rebuild the map.'
              : apiErrorMessage(err, 'Failed to load the Find results'),
          );
        },
      });
  }

  /** Begin the view's first load, once the subset ids (if any) are in hand. */
  private startLoad(): void {
    this.tileCache.setSubset(this.subset);

    // The full-dataset projection re-resolves when the active pair changes via
    // the top bar. A subset projection is tied to the ids that produced it, so
    // ignore pair changes in subset mode. The first (replayed) emission lands
    // synchronously, before the first meta is even asked for below, so it
    // routes through the gated initial load as a no-op; genuine later changes
    // reload directly (or, before the gate opens, drop the stale first meta).
    if (!this.subset) {
      this.activeContext.pair$
        .pipe(takeUntilDestroyed(this.destroyRef))
        .subscribe(() => this.reloadProjection());
    }
    // The backend lost the dataset and it has been loaded again (#5158). A
    // load does not bring the pyramid back into memory, so tiles go on 404ing
    // until something asks for a build: re-resolve the projection as on a pair
    // change, whose build restores the persisted layout (or re-fits a subset
    // from the ids in hand). Unlike a pair change this holds in subset mode,
    // since the ids are the same ones that produced the lost layout.
    this.pairRecovery.reloaded$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe(() => this.reloadProjection());

    // Ask for the first meta now, beside the settings the gate waits for,
    // rather than once they are in (#5649).
    this.firstMeta = this.requestFirstMeta();
    this.loadStarted = true;
    this.maybeStartInitialLoad();
  }

  /**
   * Send the first meta request and keep its answer for the gated first load.
   * Its region labels need nothing the gate waits for, so they are asked for
   * the moment the meta names its projection, while the gate may still be
   * holding the canvas.
   */
  private requestFirstMeta(): ReplaySubject<ProjectionMeta> {
    const first = new ReplaySubject<ProjectionMeta>(1);
    this.projectionApi
      .getMeta(this.subset)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (meta) => {
          // Taken already: the first load applies it, labels and all. Dropped:
          // it describes a pair or a backend state the view has moved past.
          if (this.firstMeta === first && (meta.point_count ?? 0) > 0) this.syncLabels(meta);
          first.next(meta);
        },
        error: (err) => first.error(err),
        complete: () => first.complete(),
      });
    return first;
  }

  /** Re-resolve the projection from scratch, or start the gated first load if
   *  it has not run yet (see {@link initialLoadStarted}). */
  private reloadProjection(): void {
    if (this.initialLoadStarted) {
      this.loadProjection();
    } else {
      // The first meta was asked of the backend state this reload replaces.
      this.firstMeta = null;
      this.maybeStartInitialLoad();
    }
  }

  ngOnDestroy(): void {
    // The overlay is rendered here; leaving the view must not leave it armed
    // to reopen over the next one.
    this.sourcePhoto.close();
    this.stopPoll();
    this.clearThumbBarTimer();
    document.removeEventListener('mousemove', this.boundPanelMove);
    document.removeEventListener('mouseup', this.boundPanelUp);
    document.removeEventListener('mousemove', this.boundDetailsMove);
    document.removeEventListener('mouseup', this.boundDetailsUp);
    document.removeEventListener('mousemove', this.boundDetailsRowMove);
    document.removeEventListener('mouseup', this.boundDetailsRowUp);
    this.removeShiftListeners();
    this.tileCache.clear();
    this.releaseEphemeralPositivesContext();
  }

  /**
   * Track the Shift key at the window level so {@link regionDrawActive} reflects
   * it. The canvas detects `event.shiftKey` directly when a drag starts, so this
   * is purely for the affordance (button + cursor); the blur reset mirrors the
   * image viewer's region-draw handling.
   */
  private setupShiftListeners(): void {
    this.keyDownHandler = (e: KeyboardEvent) => {
      if (e.key === 'Shift') this.shiftHeld.set(true);
    };
    this.keyUpHandler = (e: KeyboardEvent) => {
      if (e.key === 'Shift') this.shiftHeld.set(false);
    };
    this.blurHandler = () => this.shiftHeld.set(false);
    window.addEventListener('keydown', this.keyDownHandler);
    window.addEventListener('keyup', this.keyUpHandler);
    window.addEventListener('blur', this.blurHandler);
  }

  private removeShiftListeners(): void {
    if (this.keyDownHandler) window.removeEventListener('keydown', this.keyDownHandler);
    if (this.keyUpHandler) window.removeEventListener('keyup', this.keyUpHandler);
    if (this.blurHandler) window.removeEventListener('blur', this.blurHandler);
  }

  /**
   * Region-select armed: either the GUI toggle is on, or Shift is held. Drives
   * both the toolbar button's engaged state and the canvas crosshair cursor, so
   * holding Shift previews the Shift+drag region gesture.
   */
  get regionDrawActive(): boolean {
    return this.marqueeMode || this.shiftHeld();
  }

  /** Free a detector-positives browse context (`__detpos__<detectorId>`) when
   *  leaving the view, so its in-memory vectors + preview bytes aren't leaked. */
  private releaseEphemeralPositivesContext(): void {
    const datasetId = this.route.snapshot.paramMap.get('datasetId') || '';
    if (!datasetId.startsWith(POSITIVES_PREFIX)) return;
    const detectorId = datasetId.slice(POSITIVES_PREFIX.length);
    // Clear the active pair if it still points at this throwaway context, so
    // dashboard requests don't keep tagging a released id (unless the user
    // already switched to another dataset, in which case leave that alone).
    if (this.activeContext.datasetId === datasetId) {
      this.activeContext.setActive('', '');
    }
    this.detectorsRegistryApi.releasePositivesBrowse(detectorId).subscribe({
      error: () => {
        /* best-effort cleanup; the context is harmless if it lingers */
      },
    });
  }

  onHexHover(event: HexHoverEvent | null): void {
    this.hoverEvent = event;
  }

  /** A canvas-bin or bin-popup hover started/stopped auditioning a clip;
   *  update the shared top-left now-playing indicator. */
  onNowPlaying(event: NowPlaying | null): void {
    this.nowPlaying.set(event);
  }

  onDensityMaxChanged(max: number): void {
    this.densityMax = max;
  }

  /** Noun for the item-count chip — "positives" for a Tune-subset browse. A
   *  Find run's subset may be its Good or its Bad rows, so it stays "items". */
  get countNoun(): string {
    return this.subset && !this.resultsRunId ? 'positives' : 'items';
  }

  get atMinHexSize(): boolean {
    return this.hexScaleIndex() === 0;
  }

  get atMaxHexSize(): boolean {
    return this.hexScaleIndex() === this.HEX_SCALES.length - 1;
  }

  /** Target bin radius (CSS px) for the current named thumbnail size. Also
   *  passed to the bin popup so its preview pane tracks the on-canvas hover
   *  size. */
  get thumbnailRadius(): number {
    return BrowseCanvasComponent.DEFAULT_TARGET_RADIUS * this.HEX_SCALES[this.hexScaleIndex()];
  }

  /** Grow (+1) or shrink (-1) the on-screen thumbnail size, clamped to the
   *  range, and persist the new size as the per-media ``browse_icon_size``.
   *  Reframes the canvas so the same bins render bigger/smaller (the region
   *  shrinks/grows) without changing the binning. */
  bumpHexSize(delta: 1 | -1): void {
    const next = Math.max(
      0,
      Math.min(this.HEX_SCALES.length - 1, this.hexScaleIndex() + delta),
    );
    if (next === this.hexScaleIndex()) return;
    this.hints.markUsed('browse-thumbnail-size');
    this.hexScaleIndex.set(next);
    this.canvas()?.setThumbnailRadius(this.thumbnailRadius, true);
    this.iconSizePref.set(BrowseViewComponent.ICON_SIZES[next])?.subscribe();
  }

  /**
   * Re-resolve the per-media browser preferences (colormap, icon size) for the
   * active media type from the last settings snapshot. Called when settings
   * arrive and again once the media type is known (the projection meta names
   * it), so a saved-per-type choice is applied whichever of the two lands
   * first. (The bin shape is not a preference — it is fixed by media type and
   * reported by the projection meta.)
   */
  private applyBrowsePrefsForMediaType(): void {
    // Gate on the sticky snapshot rather than the live settings signal: a
    // refetch momentarily resets `settingsSignal()` to null, and resolving the
    // prefs against an empty dict would reset every one of them to its default.
    const s = this.lastSettings;
    if (!s) return;

    // Thumbnail media (image/video) are pinned to grayscale so the colourful
    // density presets never tint real thumbnails; the saved per-type value is
    // ignored for them (the Settings UI hides the picker to match).
    this.colormap.set(
      this.mediaTypeCaps.usesThumbnails(this.mediaType())
        ? 'gray'
        : this.colormapPref.value(),
    );

    this.hexScaleIndex.set(
      BrowseViewComponent.ICON_SIZES.indexOf(this.iconSizePref.value()),
    );
    // Seed the saved size as the overview granularity (no reframe): a settings
    // change re-bins at the current framing rather than zooming the viewport,
    // and on first load the initial fit picks the matching level. The query is
    // read untracked: this runs inside the constructor's settings effect, and
    // tracking it there would re-run that effect on every canvas mount/unmount,
    // which the decorator @ViewChild it replaces never did.
    untracked(this.canvas)?.setThumbnailRadius(this.thumbnailRadius, false);

    this.thumbnailBorder.set(this.thumbnailBorderPref.value());
    this.zoomsPerLevel.set(this.zoomsPerLevelPref.value());
    this.signposts.set(this.signpostsPref.value());

    // Global (not per-media): the client's rendering capability.
    const rawGraphics = s.browse_graphics;
    this.graphics.set(
      rawGraphics === 'full' || rawGraphics === 'reduced' ? rawGraphics : 'auto',
    );

    this.detailsDocked.set(this.binDetailsDockedPref.value());
  }

  private clamp(value: number, lo: number, hi: number): number {
    return Math.max(lo, Math.min(hi, value));
  }

  /** Largest the side panel can grow to while leaving the canvas its minimum. */
  private panelMax(): number {
    const layoutWidth = this.content()?.nativeElement.getBoundingClientRect().width ?? 0;
    const fit = layoutWidth - BrowseViewComponent.DIVIDER_WIDTH - BrowseViewComponent.CANVAS_MIN;
    return Math.min(BrowseViewComponent.PANEL_MAX, Math.max(this.panelMin(), fit));
  }

  /**
   * Smallest the side panel may shrink to, measured from the live panel content
   * so it tracks the current thumbnail size and the sort control's real width.
   *
   * The floor is the larger of two needs, exactly as requested: room for a
   * single thumbnail column (so the user can always pick one image), and room
   * for the "Sort: [select]" control to sit on its own row. Whichever is wider
   * wins — tiny thumbnails floor on the sort control; thumbnails larger than the
   * sort control floor on the thumbnail. Falls back to {@link PANEL_FLOOR}
   * before the content has laid out.
   */
  private panelMin(): number {
    // Untracked: reachable from the constructor's settings effect, which must
    // not pick up the view query as a dependency (see setThumbnailRadius above).
    const root = untracked(this.content)?.nativeElement;
    if (!root) return BrowseViewComponent.PANEL_FLOOR;
    const current = this.panelWidth();

    let oneColumn = BrowseViewComponent.PANEL_FLOOR;
    const list = root.querySelector('.bsp-list') as HTMLElement | null;
    if (list) {
      const goal = parseFloat(getComputedStyle(list).getPropertyValue('--grid-goal-width')) || 80;
      const style = getComputedStyle(list);
      const padH = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
      const bounding = list.getBoundingClientRect().width;
      const scrollbar = Math.max(0, bounding - list.clientWidth);
      // Chrome between the panel edge and the grid element (0 today, but measured
      // so any future wrapper padding is accounted for automatically).
      const chrome = Math.max(0, current - bounding);
      oneColumn = Math.ceil(goal + padH + scrollbar + chrome) + 1;
    }

    let sortRow = 0;
    const sort = root.querySelector('.bsp-sort') as HTMLElement | null;
    if (sort) {
      const toolbar = sort.closest('.bsp-toolbar') as HTMLElement | null;
      let toolbarChromeH = 0;
      if (toolbar) {
        const tstyle = getComputedStyle(toolbar);
        const tpad = parseFloat(tstyle.paddingLeft) + parseFloat(tstyle.paddingRight);
        const panelChrome = Math.max(0, current - toolbar.getBoundingClientRect().width);
        toolbarChromeH = tpad + panelChrome;
      }
      sortRow = Math.ceil(sort.getBoundingClientRect().width + toolbarChromeH) + 1;
    }

    return Math.max(BrowseViewComponent.PANEL_FLOOR, oneColumn, sortRow);
  }

  // --- Side-panel divider drag (mirrors the Find view's panel dividers) ----

  onDividerMouseDown(event: MouseEvent): void {
    event.preventDefault();
    this.dragging = true;
    this.dragMin = this.panelMin();
    this.ngZone.runOutsideAngular(() => {
      document.addEventListener('mousemove', this.boundPanelMove);
      document.addEventListener('mouseup', this.boundPanelUp);
    });
  }

  private onPanelMouseMove(event: MouseEvent): void {
    const content = this.content();
    if (!this.dragging || !content) return;
    const rect = content.nativeElement.getBoundingClientRect();
    // The panel is on the right, so its width grows as the cursor moves left.
    const fit = rect.width - BrowseViewComponent.DIVIDER_WIDTH - BrowseViewComponent.CANVAS_MIN;
    const max = Math.min(BrowseViewComponent.PANEL_MAX, Math.max(this.dragMin, fit));
    const width = this.clamp(rect.right - event.clientX, this.dragMin, max);
    // `panelWidth` is a signal read in the template's `--browse-panel-width`
    // binding, so the `.set()` schedules CD on its own — no `ngZone.run`.
    this.panelWidth.set(width);
  }

  private onPanelMouseUp(): void {
    if (!this.dragging) return;
    this.dragging = false;
    document.removeEventListener('mousemove', this.boundPanelMove);
    document.removeEventListener('mouseup', this.boundPanelUp);
    // Pop tight to the column count the user dragged to: snap away any trailing
    // empty strip so releasing never leaves a ragged half-column, then re-clamp.
    // The snap only ever shrinks toward the current columns — it can't pop the
    // panel back out wider — and the dynamic floor keeps at least one column and
    // the sort control on screen.
    const side = this.content()?.nativeElement.querySelector('.browse-side') as HTMLElement | null;
    const snapped = side ? snapPanelWidthToGridColumns(side, this.panelWidth()) : null;
    if (snapped !== null) {
      this.panelWidth.set(this.clamp(snapped, this.panelMin(), this.panelMax()));
    }
    // The user now owns the width; block the settings round-trip from resetting it.
    this.panelWidthInitialized = true;
    this.settingsState.update({ browse_panel_width: Math.round(this.panelWidth()) }).subscribe();
  }

  // --- Docked-details divider drag (left side; mirrors the right divider) ---

  onDetailsDividerMouseDown(event: MouseEvent): void {
    event.preventDefault();
    this.draggingDetails = true;
    this.ngZone.runOutsideAngular(() => {
      document.addEventListener('mousemove', this.boundDetailsMove);
      document.addEventListener('mouseup', this.boundDetailsUp);
    });
  }

  /** Largest the details panel can grow to while leaving the canvas its minimum
   *  after both dividers and the right (selection) panel. Shared by both the
   *  panel↔canvas divider drag and the in-panel row divider drag. */
  private detailsMax(rect: DOMRect): number {
    const fit =
      rect.width -
      2 * BrowseViewComponent.DIVIDER_WIDTH -
      BrowseViewComponent.CANVAS_MIN -
      this.panelWidth();
    return Math.min(
      BrowseViewComponent.PANEL_MAX,
      Math.max(BrowseViewComponent.DETAILS_FLOOR, fit),
    );
  }

  private onDetailsMouseMove(event: MouseEvent): void {
    const content = this.content();
    if (!this.draggingDetails || !content) return;
    const rect = content.nativeElement.getBoundingClientRect();
    // The details panel is on the left, so its width grows as the cursor moves
    // right.
    const width = this.clamp(
      event.clientX - rect.left,
      BrowseViewComponent.DETAILS_FLOOR,
      this.detailsMax(rect),
    );
    this.detailsPanelWidth.set(width);
  }

  private onDetailsMouseUp(): void {
    if (!this.draggingDetails) return;
    this.draggingDetails = false;
    document.removeEventListener('mousemove', this.boundDetailsMove);
    document.removeEventListener('mouseup', this.boundDetailsUp);
    this.finishDetailsDrag();
  }

  /** Snap + persist the settled details-panel width. Shared by both details
   *  dividers on release. */
  private finishDetailsDrag(): void {
    // Pop tight to the column count the user dragged to: snap away any trailing
    // empty strip so releasing never leaves a ragged half-column (mirrors the
    // right panel's snap). The docked panel reports the minimum width that still
    // shows its current columns; it only ever shrinks, so clamp just guards the
    // floor.
    const snapped = this.binPopup()?.snappedPanelWidth() ?? null;
    if (snapped !== null) {
      this.detailsPanelWidth.set(
        this.clamp(snapped, BrowseViewComponent.DETAILS_FLOOR, this.detailsPanelWidth()),
      );
    }
    // The user now owns the width; block the settings round-trip from resetting it.
    this.detailsWidthInitialized = true;
    this.settingsState
      .update({ browse_details_panel_width: Math.round(this.detailsPanelWidth()) })
      .subscribe();
  }

  // --- Docked-details in-panel row divider drag ----------------------------
  // A horizontal divider inside the docked panel, between the focused-item /
  // metadata row and the member grid. It resizes the *panel width*, not a row
  // height: the focused item is square, so dragging the divider down (a taller
  // item) is the same as widening the panel. Mapping the vertical delta 1:1 onto
  // the panel↔canvas width lets the user grow the item's vertical space directly
  // instead of reaching for the side divider and reasoning about width→height.

  onDetailsRowDividerMouseDown(event: MouseEvent): void {
    event.preventDefault();
    this.draggingDetailsRow.set(true);
    this.detailsRowStartY = event.clientY;
    this.detailsRowStartWidth = this.detailsPanelWidth();
    this.ngZone.runOutsideAngular(() => {
      document.addEventListener('mousemove', this.boundDetailsRowMove);
      document.addEventListener('mouseup', this.boundDetailsRowUp);
    });
  }

  private onDetailsRowMouseMove(event: MouseEvent): void {
    const content = this.content();
    if (!this.draggingDetailsRow() || !content) return;
    const rect = content.nativeElement.getBoundingClientRect();
    // Down (positive dy) grows the square item's height, hence the panel width;
    // up shrinks it. 1:1 because the item's height tracks the panel width.
    const dy = event.clientY - this.detailsRowStartY;
    const width = this.clamp(
      this.detailsRowStartWidth + dy,
      BrowseViewComponent.DETAILS_FLOOR,
      this.detailsMax(rect),
    );
    this.detailsPanelWidth.set(width);
  }

  private onDetailsRowMouseUp(): void {
    if (!this.draggingDetailsRow()) return;
    this.draggingDetailsRow.set(false);
    document.removeEventListener('mousemove', this.boundDetailsRowMove);
    document.removeEventListener('mouseup', this.boundDetailsRowUp);
    this.finishDetailsDrag();
  }

  /** Toggle region-select mode (drag-to-marquee without holding Shift). */
  toggleMarqueeMode(): void {
    this.marqueeMode = !this.marqueeMode;
  }

  /** Whether the current projection has any signpost labels to show. The
   *  signpost toggle is only rendered when it does: with no labels it would do
   *  nothing (#5741). */
  get hasLabels(): boolean {
    return this.labels().length > 0;
  }

  /** Toggle the region-signpost layer and persist the choice as the per-media
   *  ``browse_signposts`` setting, so the map comes back the same way. */
  toggleSignposts(): void {
    const next = !this.signposts();
    this.signposts.set(next);
    this.signpostsPref.set(next)?.subscribe();
  }

  /**
   * Fetch the region signposts for a freshly-ready projection, once per
   * ``projection_id``. Metas without ``has_labels`` (no labeler has run, or an
   * older server) clear the signs instead of fetching a guaranteed-empty list.
   * A failure just leaves the map unsigned — the signs are optional decoration,
   * never worth an error state.
   *
   * Called for the first meta as soon as it lands, before the settings gate
   * has applied it (see {@link requestFirstMeta}), so the stale-answer check
   * reads {@link labelsFetchedFor} rather than the applied {@link meta}.
   */
  private syncLabels(meta: ProjectionMeta): void {
    if (!meta.projection_id || meta.point_count === 0) return;
    if (meta.projection_id === this.labelsFetchedFor) return;
    this.labelsFetchedFor = meta.projection_id;
    this.labels.set([]);
    if (!meta.has_labels) return;
    this.projectionApi
      .getLabels(this.subset)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (resp) => {
          // Guard against a stale response landing after the projection moved on.
          if (resp.projection_id && resp.projection_id !== this.labelsFetchedFor) return;
          this.labels.set(resp.labels ?? []);
        },
        error: () => {
          /* leave the map unsigned */
        },
      });
  }

  /**
   * Keyboard shortcuts for the browse canvas: arrow keys pan, ``+``/``-`` zoom
   * (mirroring the on-screen buttons), and Ctrl/Cmd-A selects every bin fully in
   * view. Suppressed while the projection isn't ready, while the bin-details
   * popup is open (it has its own keys — see {@link BrowseBinPopupComponent}),
   * and while typing or behind a modal ({@link shortcutsBlocked}).
   */
  @HostListener('document:keydown', ['$event'])
  onKeydown(event: KeyboardEvent): void {
    if (this.status() !== 'ready' || !this.revealed() || this.contextMenuOpen) return;
    if (shortcutsBlocked()) return;

    // Ctrl/Cmd-A: fully select every bin whose silhouette sits entirely in view.
    if ((event.ctrlKey || event.metaKey) && !event.altKey && (event.key === 'a' || event.key === 'A')) {
      event.preventDefault();
      this.canvas()?.selectAllInView();
      return;
    }
    // The remaining shortcuts take no modifiers.
    if (event.ctrlKey || event.metaKey || event.altKey) return;

    switch (event.key) {
      case 'ArrowUp':
        event.preventDefault();
        this.canvas()?.panByKey(0, -1);
        break;
      case 'ArrowDown':
        event.preventDefault();
        this.canvas()?.panByKey(0, 1);
        break;
      case 'ArrowLeft':
        event.preventDefault();
        this.canvas()?.panByKey(-1, 0);
        break;
      case 'ArrowRight':
        event.preventDefault();
        this.canvas()?.panByKey(1, 0);
        break;
      case '+':
      case '=':
        event.preventDefault();
        this.zoomIn();
        break;
      case '-':
      case '_':
        event.preventDefault();
        this.zoomOut();
        break;
    }
  }

  /** Zoom in one step (narrower span, cells keep their display size). */
  zoomIn(): void {
    this.canvas()?.zoomBy(this.zoomButtonFactor);
  }

  /** Zoom out one step. */
  zoomOut(): void {
    this.canvas()?.zoomBy(1 / this.zoomButtonFactor);
  }

  /** Choose a zoom and pan so the current data just fits in view. */
  zoomToFit(): void {
    this.canvas()?.zoomToFit();
  }

  // --- Preview-audio volume (audio datasets only) -------------------------

  /** Live drag of the volume slider: update the level (and the playing preview,
   *  via the ``[volume]`` inputs) on every ``input`` without hammering the
   *  settings API — the write is deferred to {@link onVolumeCommit} on release. */
  onVolumeInput(event: Event): void {
    const v = this.clampVolume(+(event.target as HTMLInputElement).value);
    this.volume.set(v);
    if (v > 0) this.preMuteVolume = v;
  }

  /** Slider released (``change``): persist the settled level once. */
  onVolumeCommit(event: Event): void {
    const v = this.clampVolume(+(event.target as HTMLInputElement).value);
    this.setVolume(v);
  }

  /** Mute toggle: drop to 0 (remembering where we were) or restore the last
   *  non-zero level. Persists immediately since it's a discrete action. */
  toggleMute(): void {
    if (this.volume() > 0) {
      this.preMuteVolume = this.volume();
      this.setVolume(0);
    } else {
      this.setVolume(this.preMuteVolume > 0 ? this.preMuteVolume : 1);
    }
  }

  private setVolume(v: number): void {
    const clamped = this.clampVolume(v);
    this.volume.set(clamped);
    if (clamped > 0) this.preMuteVolume = clamped;
    this.settingsState.update({ volume: clamped }).subscribe();
  }

  private clampVolume(v: number): number {
    if (!Number.isFinite(v)) return this.volume();
    return Math.max(0, Math.min(1, v));
  }

  // --- Right-click bin popup ----------------------------------------------

  /** Right-click on the canvas: pop the bin's item list at the cursor (or,
   *  docked, show it in the left details panel) when it landed on a bin; clear
   *  the open details when it hit empty space. */
  onCanvasContextMenu(event: BrowseContextMenuEvent): void {
    if (event.members.length === 0) {
      this.dismissContextMenu();
      return;
    }
    this.hints.markUsed('browse-tile-details');
    this.contextMembers.set(event.members);
    this.contextRepId.set(event.repId);
    if (this.detailsDocked()) {
      // A right-click on a bin always wants the details visible, so it undoes a
      // previous dismissal (the panel's X on an empty panel) — the panel comes
      // back, showing this bin. It comes back *docked*: dismissing it never
      // changed the docked/floating choice.
      this.detailsPanelHidden.set(false);
      // Docked: the persistent left panel shows the bin — no floating window.
      // Keep the canvas's pinned enlarge (the canvas pinned it on right-click)
      // so the chosen bin stays enlarged while it's open in the panel, exactly
      // like the floating window. It's released on dismiss (the panel's X or an
      // empty-space right-click), or re-pinned when another bin is right-clicked.
      this.contextMenuOpen = false;
      return;
    }
    this.contextMenuX = event.clientX;
    this.contextMenuY = event.clientY;
    this.contextBounds = event.bounds;
    this.contextMenuOpen = true;
  }

  /**
   * The docked panel's X. With a bin showing it clears the bin (leaving the
   * empty panel and its hint); pressed on an already-empty panel there is
   * nothing left to clear, so it hides the panel itself and gives the width
   * back to the canvas. Right-clicking any bin brings it back
   * ({@link onCanvasContextMenu}).
   */
  onDetailsDismiss(): void {
    if (this.contextMembers().length === 0) {
      this.detailsPanelHidden.set(true);
      return;
    }
    this.dismissContextMenu();
  }

  dismissContextMenu(): void {
    this.contextMenuOpen = false;
    if (this.detailsDocked()) {
      // Docked: dismissal (the panel's X, or an empty-space right-click)
      // clears the shown bin; the panel itself stays, showing its empty hint.
      this.contextMembers.set([]);
      this.contextRepId.set(null);
    }
    // Release the canvas's pinned enlarge so live hover resumes on the bin now
    // under the cursor.
    this.canvas()?.unpinCell();
  }

  /** The floating window's dock button: remember the docked presentation for
   *  this media type; the open bin carries over into the panel (it reads the
   *  same ``contextMembers``). */
  onDockRequested(): void {
    this.contextMenuOpen = false;
    // Docking is an explicit ask for the panel, so it clears any earlier
    // dismissal — otherwise the window would vanish into a hidden panel.
    this.detailsPanelHidden.set(false);
    // Keep the bin pinned enlarged as it moves into the docked panel — docked
    // bins stay enlarged too now, so there's nothing to release here.
    this.persistBinDetailsDocked(true);
  }

  /** The docked panel's pop-out button: remember the floating presentation and
   *  re-open the current bin as a floating window over the canvas. */
  onPopOutRequested(): void {
    this.persistBinDetailsDocked(false);
    if (this.contextMembers().length === 0) return;
    // No summon point (the click was in the panel header) — anchor the window
    // over the upper-left of the canvas; its own clamping keeps it on-screen.
    const main = this.content()?.nativeElement.querySelector('.browse-main');
    const rect = main ? main.getBoundingClientRect() : null;
    this.contextBounds = rect;
    this.contextMenuX = rect ? rect.left + rect.width / 4 : 100;
    this.contextMenuY = rect ? rect.top + rect.height / 4 : 100;
    this.contextMenuOpen = true;
  }

  /** Persist the docked/floating choice per media type (``bin_details_docked``)
   *  and apply it locally, keeping the settings snapshot consistent. */
  private persistBinDetailsDocked(value: boolean): void {
    // `set` returns null when the media type is unknown, which is also the case
    // where the local flip is withheld: the docked choice is per media type, so
    // with nothing to key it on there is no preference to change.
    const write = this.binDetailsDockedPref.set(value);
    if (!write) return;
    this.detailsDocked.set(value);
    write.subscribe();
  }

  /**
   * Issue the right build request for the current mode: a subset build (UMAP
   * over just the handed-off ids) when in subset mode, else the full-dataset
   * build.
   */
  private buildRequest() {
    return this.subset
      ? this.projectionApi.buildSubset(this.subsetIds)
      : this.projectionApi.build();
  }

  onBuild(): void {
    if (this.subset && this.subsetIds.length === 0) {
      if (this.resultsRunId) {
        // Retry after the run could not be read: ask for it again.
        this.status.set('loading');
        this.recoverRunSubset();
        return;
      }
      // Nothing to rebuild (e.g. Retry after the handoff expired).
      this.status.set('error');
      this.errorMessage.set(this.expiredMessage);
      return;
    }
    this.enterBuilding();
    this.buildRequest()
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (resp) => {
          if (resp.status === 'ready') {
            // Already built/persisted — re-read meta so the canvas renders.
            this.loadProjection();
            return;
          }
          this.pollBuildStatus();
        },
        error: (err) => {
          this.status.set('error');
          this.errorMessage.set(
            apiErrorMessage(err, 'Failed to build the map'),
          );
        },
      });
  }

  /**
   * Whether to offer **Rebuild Map** (#5615): only once the map no longer
   * shows the items it was laid out from. Verifying items away on a Tune map
   * culls them in place ({@link dropFromBrowse}): the survivors keep the slots
   * the fit gave them among items now gone, and a rebuild re-spreads them.
   * Until then the layout is a fresh fit over exactly what is shown, so a
   * rebuild would only shuffle it, and the button stays out of the way. A
   * whole dataset's map never offers it: the server re-fits that layout
   * itself whenever the dataset's items change.
   */
  readonly rebuildOffered = computed(() => {
    const culled = this.culledLayoutId();
    return culled !== null && this.layout()?.projection_id === culled;
  });

  /** The ``projection_id`` of the layout items were last verified away from,
   *  or null. A rebuild lands under a new id, which retires the offer by
   *  itself; a cull keeps the id (it re-bins in place), so the offer stays. */
  private readonly culledLayoutId = signal<string | null>(null);

  /**
   * Whether to offer **People** (#5590): a Face dataset's people, a view of
   * the same dataset beside this one. Not on a subset map (a Find's results or
   * a detector's positives): People is about the whole dataset, and a
   * positives map is no registered dataset to open it on.
   */
  readonly peopleOffered = computed(
    () => !this.subset && this.mediaType() === PEOPLE_MEDIA_TYPE && !this.routeDatasetId().startsWith(POSITIVES_PREFIX),
  );

  /** The dataset id the URL names. */
  private readonly routeDatasetId = signal(this.route.snapshot.paramMap.get('datasetId') || '');

  /** Open this dataset's People view. Its dataset is loaded and active
   *  already, so it goes straight there; the view waits out a fit itself. */
  openPeople(): void {
    this.router.navigate(['/people', this.routeDatasetId()]);
  }

  /**
   * Re-fit UMAP over the items currently on screen and replace the layout with
   * a fresh 2-D arrangement. Unlike the bin-shape toggle (which re-bins the
   * frozen layout) or the verify cull (which re-bins minus points), this forces
   * a new UMAP fit, so the survivors of a cull re-spread. In subset mode, the
   * only one that offers it ({@link rebuildOffered}), it re-projects the
   * current ``subsetIds``; in full-dataset mode it would re-project every item
   * and overwrite the persisted canonical layout. The fit runs in the
   * background, so the view shows build progress meanwhile.
   */
  onReproject(): void {
    if (this.subset && this.subsetIds.length === 0) return;
    // The same items come back in new positions, and selection is id-based —
    // arm the one-shot survive mark so the canvas keeps it when the fresh
    // projection id lands, instead of treating the re-fit as a new projection.
    this.selection.markSurviveProjectionChange();
    this.enterBuilding();
    const request$ = this.subset
      ? this.projectionApi.reprojectSubset(this.subsetIds)
      : this.projectionApi.reproject();
    request$.pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (resp) => {
        if (resp.status === 'ready') {
          // Defensive: a forced build always re-fits, but re-read meta anyway.
          this.loadProjection();
          return;
        }
        this.pollBuildStatus();
      },
      error: (err) => {
        // Disarm: no new projection is coming, so the mark would otherwise
        // linger and wrongly exempt the next genuine projection change.
        this.selection.consumeSurviveProjectionChange();
        this.status.set('error');
        this.errorMessage.set(
          apiErrorMessage(err, 'Failed to build the map'),
        );
      },
    });
  }

  /**
   * Verify the hand-selected items in a Find-positives browse: mark them
   * good/bad in the detector's labels *and* verify them (Find-mode bulk votes
   * land in ``verified_ids``), so they leave the unverified set, then drop them
   * from this browse by re-binning the layout over the reduced id set. Both
   * "Verified Good" (*target* ``good``) and "Verified Bad" (*target* ``bad``)
   * route here. Subset mode only — wired via the selection panel's ``canVerify``
   * affordance, itself gated on ``subset``.
   */
  /**
   * The selection panel's tri-state checkbox asked to select everything in
   * view ([ ]/[-] → [x]). Forward it to the canvas, which owns the viewport;
   * this is the mouse equivalent of the ctrl-A shortcut.
   */
  onSelectAllInView(): void {
    this.canvas()?.selectAllInView();
  }

  onVerify(target: 'good' | 'bad'): void {
    const ids = this.selection.ids();
    if (ids.length === 0) return;
    this.mediasApi
      .voteBulk(ids, target, { flow: 'bulk' })
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: () => {
          this.hints.markUsed('browse-verify');
          this.dropFromBrowse(ids, target);
        },
        error: () =>
          this.toast.error({ message: 'Failed to verify the selected items.' }),
      });
  }

  /**
   * Drop *removedIds* from the browse after they've been verified as *target*
   * (good/bad). The remaining items keep their exact 2-D positions and bins —
   * the server re-bins the frozen layout in place (no UMAP re-fit), returning
   * the same ``projection_id`` with a bumped ``content_version`` so only the
   * tile cache refreshes. The viewport is left exactly where the user had it:
   * verifying may leave dead space where the culled items used to be, but a
   * surprise zoom-to-fit jump is more disruptive than that dead space. The
   * user can hit Zoom Fit themselves if they want to re-frame.
   */
  private dropFromBrowse(removedIds: number[], target: 'good' | 'bad'): void {
    const removed = new Set(removedIds);
    const remaining = this.subsetIds.filter((id) => !removed.has(id));
    this.selection.clear();
    this.pruneDetailsPanel(removed);
    const label = target === 'good' ? 'Verified Good' : 'Verified Bad';
    this.toast.success({
      message: `Marked ${removedIds.length} item${removedIds.length === 1 ? '' : 's'} ${label}.`,
    });
    this.subsetIds = remaining;
    if (remaining.length === 0) {
      // Nothing left to project; verifying emptied the browse. This is a
      // success, not an error — render the ``done`` state (green, with a
      // Back to Find button) rather than the red error state.
      this.status.set('done');
      return;
    }
    // This layout now holds gaps where the culled items were: offer a rebuild
    // (#5615). Marked before the re-bin is even asked for, so the offer stands
    // if that request fails and the map is left showing the verified items.
    this.culledLayoutId.set(this.layout()?.projection_id ?? null);
    this.projectionApi
      .subsetRemove(removedIds)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (meta) => {
          // Leave the viewport where the user had it; don't yank the camera to
          // re-fit the survivors. They can hit Zoom Fit if they want that.
          this.applyMeta(meta);
        },
        error: () =>
          this.toast.error({
            message: 'Items were verified, but the browse view could not refresh.',
          }),
      });
  }

  /**
   * Drop the *removed* ids from the bin the details panel (or floating window)
   * is showing, so it repaints instead of listing items that have just left the
   * map. The bin the user culled from is almost always the one still open on the
   * left — that is where they picked the items — so without this the panel keeps
   * a stale list of removed items long after the canvas has dropped them.
   *
   * Surviving members stay put: the cull re-bins the frozen layout in place, so
   * the bin is the same bin minus a few items, and the panel keeps showing the
   * rest. Only when the culled representative goes does the panel move to the
   * first survivor. Verifying away the *whole* bin resets the details to their
   * empty state — docked, the panel keeps its slot and shows its empty hint;
   * floating, the window closes — and releases the canvas's pinned enlarge,
   * since the bin it was holding open no longer has any items.
   */
  private pruneDetailsPanel(removed: Set<number>): void {
    const members = this.contextMembers();
    if (members.length === 0) return;
    const survivors = members.filter((id) => !removed.has(id));
    if (survivors.length === members.length) return;
    this.contextMembers.set(survivors);
    if (survivors.length === 0) {
      this.contextRepId.set(null);
      this.contextMenuOpen = false;
      this.canvas()?.unpinCell();
      return;
    }
    const rep = this.contextRepId();
    if (rep == null || removed.has(rep)) this.contextRepId.set(survivors[0]);
  }

  /**
   * Return to wherever this browse was launched from: the Tune view for a
   * Tune-positives subset, the Dashboard with the Find results reopened for a
   * Find run's subset, or the Dashboard for a full-dataset browse.
   */
  back(): void {
    if (this.resultsRunId) {
      const runId = this.resultsRunId;
      this.router.navigate(['/dashboard']).then(() => this.autofind.openResults(runId));
      return;
    }
    if (this.subset) {
      this.backToFind();
      return;
    }
    this.router.navigate(['/dashboard']);
  }

  /**
   * Return to the Find view this browse was launched from, preserving the
   * verifications: the flag tells the Find view to skip its automatic
   * re-scoring (which would re-promote the items it re-scores) and just show
   * the updated labels, with the verified items now in the right-panel pile.
   */
  private backToFind(): void {
    const datasetId = this.activeContext.datasetId;
    const detectorId = this.activeContext.modelId;
    this.browseSubset.markReturningToFind();
    if (datasetId && detectorId) {
      this.router.navigate(['/tune', datasetId, detectorId]);
    } else {
      this.router.navigate(['/dashboard']);
    }
  }

  /**
   * Enter the ready state, mounting the canvas. When we arrive from a non-ready
   * status a *fresh* canvas is created, so drop the reveal cover and wait for
   * its {@link BrowseCanvasComponent.firstViewReady}; an in-place refresh of an
   * already-ready canvas (e.g. a subset cull re-binning in place) keeps the same
   * canvas, so leave the cover state alone or it would strand a working view
   * (the existing canvas won't re-emit the one-shot signal).
   */
  private enterReady(): void {
    if (this.status() !== 'ready') {
      this.revealed.set(false);
      // A fresh canvas starts its own count and its own opening load; the last
      // one's must not linger.
      this.thumbProgress.set({ loaded: 0, total: 0 });
      this.openingViewSettled.set(false);
    }
    this.status.set('ready');
  }

  /** The canvas finished painting its opening view (the fit and the bins
   *  under it; thumbnails follow); uncover it. */
  onCanvasFirstView(): void {
    this.revealed.set(true);
  }

  /** Enter the building state with a cleared bar (a fresh build starts at 0). */
  private enterBuilding(): void {
    this.status.set('building');
    this.applyBuildProgress(null);
  }

  /** Mirror a meta's build progress onto the bar's signals. */
  private applyBuildProgress(meta: ProjectionMeta | null): void {
    this.buildProgress.set(meta?.current ?? 0);
    this.buildTotal.set(meta?.total ?? 0);
    this.buildMessage.set(meta?.message ?? '');
    this.buildStep.set(meta?.step ?? null);
    this.buildTotalSteps.set(meta?.total_steps ?? null);
    this.buildOverall.set(meta?.overall ?? null);
    this.buildStepEnd.set(meta?.overall_step_end ?? null);
    this.buildEta.set(meta?.eta_seconds ?? null);
  }

  private loadProjection(): void {
    this.status.set('loading');
    this.stopPoll();
    // The first load takes the meta already in flight (see firstMeta); every
    // later one asks again.
    const meta$ = this.firstMeta ?? this.projectionApi.getMeta(this.subset);
    this.firstMeta = null;
    meta$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (meta) => this.applyMeta(meta),
        error: (err) => {
          // The meta endpoint reports "idle" rather than 404/409, but treat a
          // missing projection defensively the same way: build it, don't ask.
          if (err.status === 404 || err.status === 409) {
            this.onBuild();
          } else {
            this.status.set('error');
            this.errorMessage.set(
              apiErrorMessage(err, 'Failed to build the map'),
            );
          }
        },
      });
  }

  /**
   * Route a freshly-fetched meta to the right state, auto-building if absent.
   */
  private applyMeta(meta: ProjectionMeta): void {
    this.meta.set(meta);
    if (meta.media_type) {
      this.mediaType.set(meta.media_type);
      this.applyBrowsePrefsForMediaType();
    }
    this.tileCache.setProjectionId(meta.projection_id ?? '');
    this.tileCache.setContentVersion(meta.content_version ?? 0);

    if ((meta.point_count ?? 0) > 0) {
      this.syncLabels(meta);
      this.enterReady();
      return;
    }
    if (meta.status === 'error') {
      this.status.set('error');
      this.errorMessage.set(meta.error || 'Failed to build the map');
      return;
    }
    if (meta.status === 'building') {
      // A build is already in flight (e.g. started at ingest); track it.
      this.status.set('building');
      this.applyBuildProgress(meta);
      this.pollBuildStatus();
      return;
    }
    // status === "idle": no projection yet. Build it automatically.
    this.onBuild();
  }

  /**
   * Watch an in-flight projection build until it lands. Re-entrant callers
   * (`applyMeta` fires on every status refresh) are absorbed: a poll already
   * running is left alone rather than restarted.
   */
  private pollBuildStatus(): void {
    if (this.poll?.active()) return;
    this.poll = pollUntil<ProjectionMeta>({
      fetch: () => this.projectionApi.getMeta(this.subset),
      apply: (meta) => this.applyBuildMeta(meta),
      onLostContact: () => {
        this.status.set('error');
        this.errorMessage.set('Lost contact with the server while building the map.');
      },
    });
  }

  /** Apply one meta polled during a build, and say whether it is still running. */
  private applyBuildMeta(meta: ProjectionMeta): PollStep {
    this.meta.set(meta);
    if (meta.media_type) {
      this.mediaType.set(meta.media_type);
      this.applyBrowsePrefsForMediaType();
    }
    this.tileCache.setProjectionId(meta.projection_id ?? '');
    if ((meta.point_count ?? 0) > 0) {
      this.syncLabels(meta);
      this.enterReady();
      return 'stop';
    }
    if (meta.status === 'error') {
      this.status.set('error');
      this.errorMessage.set(meta.error || 'Failed to build the map');
      return 'stop';
    }
    this.applyBuildProgress(meta);
    return 'continue';
  }

  private stopPoll(): void {
    this.poll?.stop();
    this.poll = null;
  }
}
