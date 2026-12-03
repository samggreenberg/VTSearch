import { ComponentFixture, TestBed } from '@angular/core/testing';
import { HttpErrorResponse } from '@angular/common/http';
import { HttpTestingController } from '@angular/common/http/testing';
import { ActivatedRoute, Router } from '@angular/router';
import { EMPTY, Observable, Subject, of, throwError } from 'rxjs';
import { Component, input, output, signal, type WritableSignal } from '@angular/core';
import { By } from '@angular/platform-browser';

import { BrowseViewComponent } from './browse-view.component';
import { BrowseMinimapComponent } from '../browse-minimap/browse-minimap.component';
import { ProjectionApiService } from '../../services/projection-api.service';
import { TileCacheService } from '../../services/tile-cache.service';
import { ActiveContextService } from '../../services/active-context.service';
import { ActiveDatasetService } from '../../services/active-dataset.service';
import { BlurStateService } from '../../services/blur-state.service';
import { PairRecoveryService } from '../../services/pair-recovery.service';
import { DetectorsRegistryApiService } from '../../services/detectors-registry-api.service';
import { SettingsStateService } from '../../services/settings-state.service';
import { AutoFindService } from '../../services/autofind.service';
import { BrowseSubsetService } from '../../services/browse-subset.service';
import { ContextBarService } from '../../services/context-bar.service';
import { DetectorsFindApiService } from '../../services/detectors-find-api.service';
import { BrowseSelectionService } from '../../services/browse-selection.service';
import { MediasApiService } from '../../services/medias-api.service';
import { DatasetsListingsApiService } from '../../services/datasets-listings-api.service';
import { VtDialogService } from '../../services/dialog.service';
import { ToastService } from '../../services/toast.service';
import { SourcePhotoService, type SourcePhotoRequest } from '../../services/source-photo.service';
import { SourcePhotoModalComponent } from '../modals/source-photo-modal/source-photo-modal.component';
import { ToastyHintComponent } from '../toasty-hint/toasty-hint.component';
import type { AppSettings } from '../../generated/api-client/models/app-settings';
import type { ProjectionMeta } from '../../models/projection.models';
import { configureZoneless } from '../../testing/zoneless-testbed';
import { makeActiveContextStub, makeSettingsStateStub } from '../../testing/mocks';
import { settleResource, settleZoneless } from '../../testing/settle-resource';
import { provideHttpTesting } from '../../testing/test-providers';

/** Stands in for Show in photo's overlay, whose lookup is its own spec's. */
@Component({ selector: 'vt-source-photo-modal', standalone: true, template: '' })
class SourcePhotoModalStub {
  readonly request = input.required<SourcePhotoRequest>();
  readonly closed = output<void>();
}

/**
 * When set, the TestBed below provides the real `SettingsStateService` over
 * `HttpTestingController` instead of the stub, so a spec can fail the real
 * `GET /api/settings`. A `describe` sets it in `beforeAll`, which runs before
 * the outer `beforeEach` builds the TestBed.
 */
let realSettingsStore = false;

/**
 * The dataset id the route names. The view reads it as it is constructed, so a
 * `describe` that needs another sets it in `beforeAll`, as for
 * {@link realSettingsStore}.
 */
let routeDatasetId = 'ds1';

/**
 * Zoneless staleness canary for the VTSBrowse view.
 * Phase 2.6 signalized
 * the 13 template-bound fields browse-view writes from its async subscribes, the
 * projection build poller, and the settings effect (`status`, `errorMessage`,
 * `meta`, …). This drives the projection-load subscribe to an error from
 * outside any bound handler and asserts the `@switch (status())` view repaints
 * to the error state with the message — with NO manual `detectChanges()`.
 */
describe('BrowseViewComponent (zoneless canary)', () => {
  let fixture: ComponentFixture<BrowseViewComponent>;
  let metaSubject: Subject<ProjectionMeta>;
  let query: Record<string, string>;
  let subsetHandoff: { datasetId: string; ids: number[]; detectors?: string[] } | null;
  let navigate: ReturnType<typeof vi.fn>;
  let openResults: ReturnType<typeof vi.fn>;
  /** What `GET /api/autofind/runs/<id>` answers; reassigned per test. */
  let getAutofindRun: ReturnType<typeof vi.fn>;
  /** Fired by hand where a test needs "the backend lost the dataset and it has
   *  been loaded again" (#5158). */
  let pairReloaded: Subject<void>;
  /** The open Show in photo overlay, as `SourcePhotoService` holds it. */
  let sourcePhotoRequest: ReturnType<typeof signal<SourcePhotoRequest | null>>;
  let closeSourcePhoto: ReturnType<typeof vi.fn>;
  /** The user's settings, as the stubbed `SettingsStateService` holds them. */
  let settingsValue: WritableSignal<AppSettings | null>;

  beforeEach(async () => {
    metaSubject = new Subject<ProjectionMeta>();
    pairReloaded = new Subject<void>();
    query = {};
    subsetHandoff = null;
    navigate = vi.fn(() => Promise.resolve(true));
    openResults = vi.fn();
    getAutofindRun = vi.fn((): Observable<unknown> => EMPTY);
    sourcePhotoRequest = signal<SourcePhotoRequest | null>(null);
    closeSourcePhoto = vi.fn(() => sourcePhotoRequest.set(null));

    const noop = () => {};
    const projectionStub: Partial<ProjectionApiService> = {
      getMeta: () => metaSubject.asObservable(),
      // The post-verify cull's in-place re-bin. Left un-emitting so the verify
      // tests below assert what the panel does *before* the server answers —
      // which is the whole point: the details must repaint on the click, not a
      // round-trip later.
      subsetRemove: () => EMPTY as unknown as ReturnType<ProjectionApiService['subsetRemove']>,
    };
    const tileCacheStub: Partial<TileCacheService> = {
      setSubset: noop,
      setProjectionId: noop,
      setContentVersion: noop,
      clear: noop,
      // What the canvas reads once a test takes the view to `ready`: no tile
      // ever arrives, so it paints an empty map.
      tileLoaded$: new Subject(),
      getTile: () => null,
      getCached: () => null,
      prefetch: noop,
    };
    const activeContextStub = makeActiveContextStub({
      pair$: EMPTY,
      datasetId: '',
      modelId: '',
      setActive: noop,
    });
    const detectorsStub: Partial<DetectorsRegistryApiService> = {
      releasePositivesBrowse: () =>
        of(undefined) as unknown as ReturnType<
          DetectorsRegistryApiService['releasePositivesBrowse']
        >,
    };
    // Settings resolve (as they do in production): the browse view holds its
    // first projection load until settings + media type are in, so it applies
    // the saved per-media display prefs before the first canvas fit. The stub
    // carries the real `perMediaType`, which the view's per-media prefs are
    // built on (see `makeSettingsStateStub`).
    const { stub: settingsStub, settings } = makeSettingsStateStub({
      error: signal(null) as unknown as SettingsStateService['error'],
      update: () => of({}) as ReturnType<SettingsStateService['update']>,
    });
    settingsValue = settings;
    settingsValue.set({});
    const subsetStub: Partial<BrowseSubsetService> = {
      take: () => subsetHandoff,
      markReturningToFind: noop,
    };
    const mediasStub: Partial<MediasApiService> = {
      voteBulk: () =>
        of({ ok: true, changed: 0, missing: [] }) as ReturnType<MediasApiService['voteBulk']>,
    };
    const routeStub = {
      snapshot: {
        queryParamMap: { get: (key: string) => query[key] ?? null },
        paramMap: { get: (key: string) => (key === 'datasetId' ? routeDatasetId : null) },
      },
    } as unknown as ActivatedRoute;
    const routerStub = { navigate } as unknown as Router;

    await configureZoneless({
      imports: [BrowseViewComponent],
      providers: [
        { provide: ProjectionApiService, useValue: projectionStub },
        { provide: TileCacheService, useValue: tileCacheStub },
        { provide: ActiveContextService, useValue: activeContextStub },
        // The canvas's blur wiring (#5689) has its own specs; nothing here is blurred.
        { provide: ActiveDatasetService, useValue: { activeId: signal('') } },
        { provide: BlurStateService, useValue: { retain: () => noop, blurredIn: () => () => false } },
        { provide: PairRecoveryService, useValue: { reloaded$: pairReloaded.asObservable() } },
        { provide: DetectorsRegistryApiService, useValue: detectorsStub },
        ...(realSettingsStore
          ? provideHttpTesting()
          : [{ provide: SettingsStateService, useValue: settingsStub }]),
        { provide: BrowseSubsetService, useValue: subsetStub },
        { provide: AutoFindService, useValue: { openResults } },
        { provide: DetectorsFindApiService, useValue: { getAutofindRun } },
        { provide: MediasApiService, useValue: mediasStub },
        // ngOnInit calls MediaTypeCapabilityService.ensureLoaded(), which lazily
        // resolves this service to fetch the thumbnail-type registry. The canary
        // DS is audio, so the served set must mark audio as thumbnail-backed.
        {
          provide: DatasetsListingsApiService,
          useValue: {
            getMediaTypes: () =>
              of({
                media_types: [
                  { type_id: 'image', name: 'Image', has_thumbnail: true },
                  { type_id: 'video', name: 'Video', has_thumbnail: true },
                  { type_id: 'document', name: 'Document', has_thumbnail: true },
                  { type_id: 'audio', name: 'Audio', has_thumbnail: true },
                  { type_id: 'text', name: 'Text', has_thumbnail: false },
                ],
              }),
          },
        },
        { provide: VtDialogService, useValue: {} },
        { provide: ToastService, useValue: { error: () => {}, success: () => {} } },
        { provide: ActivatedRoute, useValue: routeStub },
        { provide: Router, useValue: routerStub },
        {
          provide: SourcePhotoService,
          useValue: {
            offered: signal(false),
            request: sourcePhotoRequest,
            open: vi.fn(),
            close: closeSourcePhoto,
          },
        },
      ],
    })
      .overrideComponent(BrowseViewComponent, {
        remove: { imports: [SourcePhotoModalComponent] },
        add: { imports: [SourcePhotoModalStub] },
      })
      .compileComponents();

    fixture = TestBed.createComponent(BrowseViewComponent);
  });

  afterEach(() => fixture.destroy());

  /**
   * Open a ready map of audio. The docked/floating choice is kept per media
   * type, which the meta names, so the toggles only act once a map is up (as
   * they only exist on one).
   */
  async function openAudioMap(): Promise<void> {
    await settleZoneless(fixture);
    metaSubject.next({
      projection_id: 'p1',
      bounds: [0, 0, 1, 1],
      base_radius: 1,
      tile_span: 1,
      point_count: 12,
      levels: [0],
      status: 'ready',
      media_type: 'audio',
    } as unknown as ProjectionMeta);
    await settleZoneless(fixture);
  }

  it('repaints to the error state when the projection load subscribe errors, no manual detectChanges', async () => {
    await settleZoneless(fixture);

    // ngOnInit's loadProjection has issued getMeta but it hasn't emitted: the
    // view is in the `loading` state.
    expect(fixture.nativeElement.querySelector('.browse-status-message')!.textContent).toContain(
      'Loading map',
    );
    expect(fixture.nativeElement.querySelector('.browse-status-error')).toBeNull();

    // Production channel: the getMeta subscribe errors (non-404), writing the
    // `status` + `errorMessage` signals from an async callback.
    metaSubject.error({ status: 500, error: { message: 'projection exploded' } });
    await settleZoneless(fixture);

    const errEl = fixture.nativeElement.querySelector('.browse-status-error');
    expect(errEl).not.toBeNull();
    expect(errEl!.textContent).toContain('projection exploded');
  });

  // Issue #3500: the full-dataset build is the app's longest wait, so its
  // status line must surface the server's remaining-time estimate the way the
  // subset prep screen already does. The estimate is withheld for the first
  // few seconds of a build and throughout the count-less UMAP fit, so the
  // no-estimate opening state is normal and must render nothing rather than a
  // placeholder.
  it('renders the build ETA beside the count once the server offers one', async () => {
    await settleZoneless(fixture);

    const building = (extra: Partial<ProjectionMeta>): ProjectionMeta =>
      ({
        projection_id: 'p1',
        bounds: [0, 0, 1, 1],
        base_radius: 1,
        tile_span: 1,
        point_count: 0,
        levels: [],
        status: 'building',
        current: 40,
        total: 100,
        message: 'binning',
        step: 2,
        total_steps: 3,
        overall: 0.4,
        ...extra,
      }) as ProjectionMeta;

    // Opening state: the tracker has not yet earned an estimate.
    metaSubject.next(building({ eta_seconds: null }));
    await settleZoneless(fixture);

    const count = fixture.nativeElement.querySelector('.browse-status-count') as HTMLElement;
    expect(count).not.toBeNull();
    expect(count.textContent).toContain('40 / 100');
    expect(count.querySelector('.browse-status-eta')).toBeNull();

    // The estimate arrives on a later poll and joins the same line, rendered
    // through the shared `formatEta` (no client-side re-rounding).
    metaSubject.next(building({ current: 55, eta_seconds: 90 }));
    await settleZoneless(fixture);

    expect(fixture.nativeElement.querySelector('.browse-status-eta')!.textContent).toContain(
      'About 1.5 min left',
    );

    // A phase that reports no estimate clears it rather than leaving the stale
    // figure up.
    metaSubject.next(building({ current: 70, eta_seconds: null }));
    await settleZoneless(fixture);
    expect(fixture.nativeElement.querySelector('.browse-status-eta')).toBeNull();
  });

  it('covers the canvas until it reports its opening layout is painted', async () => {
    await settleZoneless(fixture);
    const component = fixture.componentInstance;

    // On entry the canvas is covered so the user never sees the framing jump.
    expect(component.revealed()).toBe(false);

    // The canvas signals its bins are on screen → uncover it. Thumbnails are
    // not waited for (#5636): they fill in under the loading bar.
    component.onCanvasFirstView();
    expect(component.revealed()).toBe(true);
  });

  describe('while the thumbnails on screen load (#5636)', () => {
    const ready = {
      projection_id: 'p1',
      bounds: [0, 0, 1, 1],
      base_radius: 1,
      tile_span: 1,
      point_count: 12,
      levels: [0],
      status: 'ready',
      media_type: 'audio',
    } as unknown as ProjectionMeta;

    /** Open an image dataset's map and lift its cover. */
    async function openMap(): Promise<HTMLElement> {
      await settleZoneless(fixture);
      metaSubject.next({ ...ready, media_type: 'image' });
      await settleZoneless(fixture);
      fixture.componentInstance.onCanvasFirstView();
      await settleZoneless(fixture);
      return fixture.nativeElement as HTMLElement;
    }

    /** Let real time pass (the bar's show-delay is a plain timeout). */
    const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

    it('shows the map under a bar that counts them in, after a beat', async () => {
      const el = await openMap();
      const component = fixture.componentInstance;
      expect(el.querySelector('.browse-preload-cover')).toBeNull();

      component.onThumbProgress({ loaded: 3, total: 10 });
      await settleZoneless(fixture);
      // Not straight away: a load that lands within the beat never shows it.
      expect(el.querySelector('.browse-thumb-progress')).toBeNull();
      await wait(350);
      await settleZoneless(fixture);

      const bar = el.querySelector('.browse-thumb-progress');
      expect(bar).not.toBeNull();
      expect(bar!.querySelector('.browse-thumb-progress-count')!.textContent).toContain('3 / 10');

      component.onThumbProgress({ loaded: 7, total: 10 });
      await settleZoneless(fixture);
      expect(el.querySelector('.browse-thumb-progress-count')!.textContent).toContain('7 / 10');

      // The last one lands: the bar goes at once.
      component.onThumbProgress({ loaded: 10, total: 10 });
      await settleZoneless(fixture);
      expect(el.querySelector('.browse-thumb-progress')).toBeNull();
    });

    it('never flashes the bar for thumbnails that land within the beat', async () => {
      await openMap();
      const component = fixture.componentInstance;

      component.onThumbProgress({ loaded: 0, total: 4 });
      await settleZoneless(fixture);
      component.onThumbProgress({ loaded: 4, total: 4 });
      await settleZoneless(fixture);
      await wait(400);
      await settleZoneless(fixture);
      expect(component.thumbBarShown()).toBe(false);
      expect(fixture.nativeElement.querySelector('.browse-thumb-progress')).toBeNull();
    });

    it('holds the minimap tile fetch until the opening load settles', async () => {
      await openMap();
      const minimap = fixture.debugElement.query(By.directive(BrowseMinimapComponent))
        .componentInstance as BrowseMinimapComponent;
      expect(minimap.fetchTiles()).toBe(false);

      fixture.componentInstance.onOpeningViewSettled();
      await settleZoneless(fixture);
      expect(minimap.fetchTiles()).toBe(true);
    });
  });

  it('engages region-draw while Shift is held, releasing on keyup and blur', async () => {
    await settleZoneless(fixture);
    const component = fixture.componentInstance;

    // Idle: neither the GUI toggle nor Shift is active.
    expect(component.shiftHeld()).toBe(false);
    expect(component.regionDrawActive).toBe(false);

    // Holding Shift previews the region-select gesture (button + cursor).
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Shift' }));
    expect(component.shiftHeld()).toBe(true);
    expect(component.regionDrawActive).toBe(true);

    // Releasing Shift disengages it again.
    window.dispatchEvent(new KeyboardEvent('keyup', { key: 'Shift' }));
    expect(component.shiftHeld()).toBe(false);
    expect(component.regionDrawActive).toBe(false);

    // A window blur (alt-tab) drops a stuck Shift so the view never strands.
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Shift' }));
    expect(component.shiftHeld()).toBe(true);
    window.dispatchEvent(new Event('blur'));
    expect(component.shiftHeld()).toBe(false);

    // The GUI toggle keeps engaging region-draw independently of Shift.
    component.toggleMarqueeMode();
    expect(component.regionDrawActive).toBe(true);
  });

  it('routes a right-clicked bin into the docked panel (not a floating popup) when docked', async () => {
    await settleZoneless(fixture);
    const component = fixture.componentInstance;
    // Force the docked presentation for the active media type.
    component.detailsDocked.set(true);

    component.onCanvasContextMenu({
      members: [3, 4, 5],
      repId: 4,
      clientX: 120,
      clientY: 140,
      bounds: null,
    } as unknown as Parameters<typeof component.onCanvasContextMenu>[0]);

    // The docked panel shows the bin (members carried), and NO floating popup opens.
    expect(component.contextMembers()).toEqual([3, 4, 5]);
    expect(component.contextRepId()).toBe(4);
    expect(component.contextMenuOpen).toBe(false);

    // The panel's X clears the shown bin but leaves the panel itself docked.
    component.onDetailsDismiss();
    expect(component.contextMembers()).toEqual([]);
    expect(component.detailsDocked()).toBe(true);
    expect(component.detailsPanelShown()).toBe(true);
  });

  it("hides the empty details panel on a second X, and a right-clicked bin brings it back docked", async () => {
    await settleZoneless(fixture);
    const component = fixture.componentInstance;
    component.detailsDocked.set(true);
    expect(component.detailsPanelShown()).toBe(true);

    // X with nothing showing: there is no bin left to clear, so the panel itself
    // goes away and the canvas takes back its width.
    component.onDetailsDismiss();
    expect(component.detailsPanelHidden()).toBe(true);
    expect(component.detailsPanelShown()).toBe(false);
    // Dismissing is not a presentation change: the docked choice is untouched.
    expect(component.detailsDocked()).toBe(true);

    // Right-clicking a bin brings the panel back — docked, showing that bin,
    // with no floating window.
    component.onCanvasContextMenu({
      members: [11, 12],
      repId: 11,
      clientX: 60,
      clientY: 70,
      bounds: null,
    } as unknown as Parameters<typeof component.onCanvasContextMenu>[0]);
    expect(component.detailsPanelHidden()).toBe(false);
    expect(component.detailsPanelShown()).toBe(true);
    expect(component.contextMenuOpen).toBe(false);
    expect(component.contextMembers()).toEqual([11, 12]);
  });

  it('un-hides the details panel when a floating window is docked into it', async () => {
    await openAudioMap();
    const component = fixture.componentInstance;

    // Hide the docked panel, then work in the floating presentation instead.
    component.onDetailsDismiss();
    expect(component.detailsPanelHidden()).toBe(true);
    component.detailsDocked.set(false);
    component.onCanvasContextMenu({
      members: [21],
      repId: 21,
      clientX: 10,
      clientY: 10,
      bounds: null,
    } as unknown as Parameters<typeof component.onCanvasContextMenu>[0]);
    expect(component.contextMenuOpen).toBe(true);

    // Docking that window must not drop it into a hidden panel.
    component.onDockRequested();
    expect(component.detailsPanelHidden()).toBe(false);
    expect(component.detailsPanelShown()).toBe(true);
  });

  it('carries the open bin across dock / pop-out toggles', async () => {
    await openAudioMap();
    const component = fixture.componentInstance;

    // Force the floating presentation (docked is the default) before opening a bin.
    component.detailsDocked.set(false);
    component.onCanvasContextMenu({
      members: [7, 8],
      repId: 7,
      clientX: 100,
      clientY: 100,
      bounds: null,
    } as unknown as Parameters<typeof component.onCanvasContextMenu>[0]);
    expect(component.contextMenuOpen).toBe(true);

    // Dock: the floating window closes, the panel takes over the same bin.
    component.onDockRequested();
    expect(component.detailsDocked()).toBe(true);
    expect(component.contextMenuOpen).toBe(false);
    expect(component.contextMembers()).toEqual([7, 8]);

    // Pop out: the panel's bin re-opens as a floating window at a default anchor.
    component.onPopOutRequested();
    expect(component.detailsDocked()).toBe(false);
    expect(component.contextMenuOpen).toBe(true);
    expect(component.contextMembers()).toEqual([7, 8]);
  });

  it('prunes verified items out of the open bin so the details panel repaints', async () => {
    await settleZoneless(fixture);
    const component = fixture.componentInstance;
    const selection = fixture.debugElement.injector.get(BrowseSelectionService);

    // A Find-positives browse with a bin open in the docked left panel.
    component.subset = true;
    component.subsetIds = [1, 2, 3, 4];
    component.detailsDocked.set(true);
    component.onCanvasContextMenu({
      members: [1, 2, 3],
      repId: 2,
      clientX: 0,
      clientY: 0,
      bounds: null,
    } as unknown as Parameters<typeof component.onCanvasContextMenu>[0]);

    // Verify two of that bin's items away — the representative among them.
    selection.addAll([1, 2]);
    component.onVerify('bad');
    await settleZoneless(fixture);

    // The panel drops the removed items and keeps the survivor, moving the
    // representative off the culled one instead of showing a stale bin.
    expect(component.contextMembers()).toEqual([3]);
    expect(component.contextRepId()).toBe(3);
    // The map lost them too, and the selection they came from is empty again.
    expect(component.subsetIds).toEqual([3, 4]);
    expect(selection.size).toBe(0);
  });

  it('resets the details panel to empty when the whole open bin is verified away', async () => {
    await settleZoneless(fixture);
    const component = fixture.componentInstance;
    const selection = fixture.debugElement.injector.get(BrowseSelectionService);

    component.subset = true;
    component.subsetIds = [1, 2, 3];
    component.detailsDocked.set(true);
    component.onCanvasContextMenu({
      members: [1, 2],
      repId: 1,
      clientX: 0,
      clientY: 0,
      bounds: null,
    } as unknown as Parameters<typeof component.onCanvasContextMenu>[0]);

    // Every member of the open bin goes.
    selection.addAll([1, 2]);
    component.onVerify('good');
    await settleZoneless(fixture);

    // Empty details, not a stale bin of removed items. The panel itself stays
    // docked (showing its empty hint) — only its contents were cleared.
    expect(component.contextMembers()).toEqual([]);
    expect(component.contextRepId()).toBeNull();
    expect(component.detailsPanelShown()).toBe(true);
  });

  it('leaves the open bin alone when the verified items came from elsewhere', async () => {
    await settleZoneless(fixture);
    const component = fixture.componentInstance;
    const selection = fixture.debugElement.injector.get(BrowseSelectionService);

    component.subset = true;
    component.subsetIds = [1, 2, 3, 4];
    component.detailsDocked.set(true);
    component.onCanvasContextMenu({
      members: [1, 2],
      repId: 1,
      clientX: 0,
      clientY: 0,
      bounds: null,
    } as unknown as Parameters<typeof component.onCanvasContextMenu>[0]);

    // The user selected items from other bins (marquee, select-all-in-view).
    selection.addAll([3, 4]);
    component.onVerify('bad');
    await settleZoneless(fixture);

    expect(component.contextMembers()).toEqual([1, 2]);
    expect(component.contextRepId()).toBe(1);
  });

  it('persists the details panel width from a divider drag, clamped', async () => {
    await settleZoneless(fixture);
    const component = fixture.componentInstance;
    const updates: Record<string, unknown>[] = [];
    const settings = TestBed.inject(SettingsStateService);
    (settings.update as unknown) = (u: Record<string, unknown>) => {
      updates.push(u);
      return of({});
    };

    component.onDetailsDividerMouseDown({ preventDefault: () => {} } as MouseEvent);
    // Release commits the settled width to settings.
    (component as unknown as { onDetailsMouseUp(): void }).onDetailsMouseUp();

    expect(updates.some((u) => 'browse_details_panel_width' in u)).toBe(true);
  });

  it('resizes the details panel from the in-panel row divider: a vertical drag maps 1:1 to panel width', async () => {
    await settleZoneless(fixture);
    const component = fixture.componentInstance;
    const updates: Record<string, unknown>[] = [];
    const settings = TestBed.inject(SettingsStateService);
    (settings.update as unknown) = (u: Record<string, unknown>) => {
      updates.push(u);
      return of({});
    };

    // A wide layout so neither the floor nor the max clamps this drag.
    (component as unknown as { content: () => unknown }).content = () => ({
      nativeElement: { getBoundingClientRect: () => ({ width: 2000, left: 0, right: 2000 }) },
    });

    const startWidth = component.detailsPanelWidth();
    component.onDetailsRowDividerMouseDown({
      preventDefault: () => {},
      clientY: 100,
    } as unknown as MouseEvent);
    expect(component.draggingDetailsRow()).toBe(true);

    // Dragging the divider DOWN 60px grows the panel by 60 — the focused item is
    // square, so a taller item is a wider panel (the whole point of this divider).
    (component as unknown as { onDetailsRowMouseMove(e: MouseEvent): void }).onDetailsRowMouseMove({
      clientY: 160,
    } as unknown as MouseEvent);
    expect(component.detailsPanelWidth()).toBeCloseTo(startWidth + 60);

    // Dragging back UP past the start shrinks it below the start width.
    (component as unknown as { onDetailsRowMouseMove(e: MouseEvent): void }).onDetailsRowMouseMove({
      clientY: 60,
    } as unknown as MouseEvent);
    expect(component.detailsPanelWidth()).toBeLessThan(startWidth);

    // Release ends the drag and commits the settled width to settings.
    (component as unknown as { onDetailsRowMouseUp(): void }).onDetailsRowMouseUp();
    expect(component.draggingDetailsRow()).toBe(false);
    expect(updates.some((u) => 'browse_details_panel_width' in u)).toBe(true);
  });

  it('drives preview-audio volume from the toolbar: slider lowers the level and mute round-trips', async () => {
    await settleZoneless(fixture);
    const component = fixture.componentInstance;

    // Settings resolved to {} → volume defaults to full.
    expect(component.volume()).toBe(1);

    // Dragging the slider lowers the level (this signal feeds the `[volume]`
    // inputs on the hover-preview + bin-popup, quieting a playing clip live).
    component.onVolumeInput({ target: { value: '0.3' } } as unknown as Event);
    expect(component.volume()).toBeCloseTo(0.3);

    // Muting drops to 0; unmuting restores the pre-mute level, not full volume.
    component.toggleMute();
    expect(component.volume()).toBe(0);
    component.toggleMute();
    expect(component.volume()).toBeCloseTo(0.3);

    // A committed (released) value clamps into [0, 1].
    component.onVolumeCommit({ target: { value: '5' } } as unknown as Event);
    expect(component.volume()).toBe(1);
  });

  // #5158: a restart takes the dataset, and the pyramid held in memory with it.
  // Loading the dataset again does not bring the pyramid back (tiles go on
  // failing until something asks for a build), so the view must re-resolve
  // its projection, whose build restores the persisted layout.
  describe('when the lost dataset is loaded again (#5158)', () => {
    let metas: Subject<ProjectionMeta>[];
    let build: ReturnType<typeof vi.fn>;

    const ready = {
      projection_id: 'p1',
      bounds: [0, 0, 1, 1],
      base_radius: 1,
      tile_span: 1,
      point_count: 12,
      levels: [0],
      status: 'ready',
      media_type: 'audio',
    } as unknown as ProjectionMeta;

    beforeEach(() => {
      // One subject per meta fetch, so each answer reaches only the request
      // it belongs to.
      metas = [];
      build = vi.fn(() => of({ status: 'ready', projection_id: 'p1' }));
      const api = TestBed.inject(ProjectionApiService);
      api.getMeta = vi.fn(() => {
        const meta = new Subject<ProjectionMeta>();
        metas.push(meta);
        return meta.asObservable();
      });
      api.build = build as unknown as ProjectionApiService['build'];
    });

    /** Answer the latest meta fetch. Taken first: an answer can start the next. */
    function answer(meta: ProjectionMeta): void {
      const latest = metas[metas.length - 1];
      latest.next(meta);
      latest.complete();
    }

    it('asks for the projection again, rebuilding it from what the server kept', async () => {
      await settleZoneless(fixture);
      const component = fixture.componentInstance;
      answer(ready);
      await settleZoneless(fixture);
      expect(component.status()).toBe('ready');
      expect(metas.length).toBe(1);

      pairReloaded.next();
      await settleZoneless(fixture);
      // Started over: the canvas is down and the meta asked for afresh.
      expect(component.status()).toBe('loading');
      expect(metas.length).toBe(2);

      // The reloaded dataset has no pyramid in memory yet, so the view asks
      // for a build, which answers from the layout persisted beside the
      // dataset without a fit.
      answer({ status: 'idle' } as ProjectionMeta);
      await settleZoneless(fixture);
      expect(build).toHaveBeenCalledTimes(1);
      expect(metas.length).toBe(3);

      answer(ready);
      await settleZoneless(fixture);
      expect(component.status()).toBe('ready');
      expect(component.revealed()).toBe(false);
    });

    it('re-fits a subset from the ids in hand, which a pair change would not', async () => {
      query = { subset: '1' };
      subsetHandoff = { datasetId: 'ds1', ids: [1, 2] };
      const api = TestBed.inject(ProjectionApiService);
      const buildSubset = vi.fn(() => of({ status: 'building', job_id: 'j1' }));
      api.buildSubset = buildSubset as unknown as ProjectionApiService['buildSubset'];

      await settleZoneless(fixture);
      answer(ready);
      await settleZoneless(fixture);

      pairReloaded.next();
      await settleZoneless(fixture);
      answer({ status: 'idle' } as ProjectionMeta);
      await settleZoneless(fixture);

      expect(buildSubset).toHaveBeenCalledWith([1, 2]);
      expect(fixture.componentInstance.status()).toBe('building');
    });
  });

  // #5649: on a remote server every request the view chains before the canvas
  // mounts is a full round trip. The first meta goes out with the settings,
  // and only its *apply* (which mounts and fits the canvas) waits for them.
  describe('before the canvas mounts (#5649)', () => {
    let metas: Subject<ProjectionMeta>[];
    let getLabels: ReturnType<typeof vi.fn>;
    let labels: Subject<{ status: string; projection_id: string; labels: unknown[] }>;

    const ready = {
      projection_id: 'p1',
      bounds: [0, 0, 1, 1],
      base_radius: 1,
      tile_span: 1,
      point_count: 12,
      levels: [0],
      status: 'ready',
      media_type: 'audio',
      has_labels: true,
    } as unknown as ProjectionMeta;

    beforeEach(() => {
      metas = [];
      labels = new Subject();
      const api = TestBed.inject(ProjectionApiService);
      api.getMeta = vi.fn(() => {
        const meta = new Subject<ProjectionMeta>();
        metas.push(meta);
        return meta.asObservable();
      });
      getLabels = vi.fn(() => labels.asObservable());
      api.getLabels = getLabels as unknown as ProjectionApiService['getLabels'];
      // The settings are still on their way when the view starts.
      settingsValue.set(null);
    });

    /** Answer meta fetch *n* (0-based). */
    function answer(n: number, meta: ProjectionMeta): void {
      metas[n].next(meta);
      metas[n].complete();
    }

    it('asks for the meta at once, without waiting for the settings', async () => {
      await settleZoneless(fixture);
      expect(metas.length).toBe(1);
      expect(fixture.componentInstance.status()).toBe('loading');
    });

    it('holds the canvas until the settings are in, then fits it at the saved size from that same meta', async () => {
      await settleZoneless(fixture);
      const component = fixture.componentInstance;
      answer(0, ready);
      await settleZoneless(fixture);
      // The meta is in but the saved cell size is not: no canvas yet.
      expect(component.status()).toBe('loading');
      expect(fixture.nativeElement.querySelector('vt-browse-canvas')).toBeNull();

      settingsValue.set({ browse_icon_size: { audio: 'XL' } } as unknown as AppSettings);
      await settleZoneless(fixture);
      expect(component.status()).toBe('ready');
      expect(component.mediaType()).toBe('audio');
      // The size the canvas mounts at is the saved one, not the default M.
      expect(BrowseViewComponent.ICON_SIZES[component.hexScaleIndex()]).toBe('XL');
      // The meta already in hand was applied; it was not asked for again.
      expect(metas.length).toBe(1);
    });

    it('opens as soon as the meta lands when the settings came first', async () => {
      settingsValue.set({});
      await settleZoneless(fixture);
      answer(0, ready);
      await settleZoneless(fixture);
      expect(fixture.componentInstance.status()).toBe('ready');
      expect(metas.length).toBe(1);
    });

    it('asks for the region labels once the meta names its projection, while the canvas is still held', async () => {
      await settleZoneless(fixture);
      const component = fixture.componentInstance;
      answer(0, ready);
      await settleZoneless(fixture);
      expect(getLabels).toHaveBeenCalledTimes(1);
      expect(component.status()).toBe('loading');

      // Labels that land before the gate opens are kept for the map.
      labels.next({ status: 'ready', projection_id: 'p1', labels: [{ text: 'owls' }] });
      settingsValue.set({});
      await settleZoneless(fixture);
      expect(component.status()).toBe('ready');
      expect(component.labels()).toEqual([{ text: 'owls' }]);
      // Applying the meta does not ask for them twice.
      expect(getLabels).toHaveBeenCalledTimes(1);
    });

    it('drops a first meta asked of a pair the view has since moved off', async () => {
      const pairs = new Subject<{ datasetId: string; modelId: string }>();
      (TestBed.inject(ActiveContextService) as { pair$: unknown }).pair$ = pairs.asObservable();
      await settleZoneless(fixture);
      const component = fixture.componentInstance;
      expect(metas.length).toBe(1);

      // The pair moves while the settings are still out.
      pairs.next({ datasetId: 'ds2', modelId: '' });
      answer(0, { ...ready, projection_id: 'old' } as ProjectionMeta);
      await settleZoneless(fixture);
      // The old pair's meta asks for no labels, and opens nothing.
      expect(getLabels).not.toHaveBeenCalled();

      settingsValue.set({});
      await settleZoneless(fixture);
      // The gate asks afresh, and applies only that answer.
      expect(metas.length).toBe(2);
      expect(component.status()).toBe('loading');
      answer(1, ready);
      await settleZoneless(fixture);
      expect(component.status()).toBe('ready');
      expect(component.meta()?.projection_id).toBe('p1');
    });
  });

  /**
   * #5658: after a failed settings load, reading the real store's settings
   * threw, and the view's settings effect reads them before it checks the
   * error. So a failure that landed after the view started never reached the
   * gate, and "Loading map…" stayed up for good.
   */
  describe('when the settings load fails (#5658)', () => {
    // The returned function runs once this block's tests are done.
    beforeAll(() => {
      realSettingsStore = true;
      return () => {
        realSettingsStore = false;
      };
    });

    it('opens the map at the default prefs once a late settings failure lands', async () => {
      const httpMock = TestBed.inject(HttpTestingController);
      // Settled by ticking, not `settleZoneless`: the fixture is not stable
      // while the settings GET is out (the resource holds a pending task).
      await settleResource();
      const component = fixture.componentInstance;
      metaSubject.next({
        projection_id: 'p1',
        bounds: [0, 0, 1, 1],
        base_radius: 1,
        tile_span: 1,
        point_count: 12,
        levels: [0],
        status: 'ready',
        media_type: 'audio',
      } as unknown as ProjectionMeta);
      await settleResource();
      // The meta is in, but the view waits for the settings.
      expect(component.status()).toBe('loading');

      httpMock
        .expectOne('/api/settings')
        .flush({ message: 'boom' }, { status: 500, statusText: 'Internal Server Error' });
      await settleZoneless(fixture);

      expect(component.status()).toBe('ready');
      expect(fixture.nativeElement.querySelector('vt-browse-canvas')).not.toBeNull();
      expect(BrowseViewComponent.ICON_SIZES[component.hexScaleIndex()]).toBe('M');
      expect(component.signposts()).toBe(true);
    });
  });

  describe('the People button (#5590)', () => {
    const ready = {
      projection_id: 'p1',
      bounds: [0, 0, 1, 1],
      base_radius: 1,
      tile_span: 1,
      point_count: 12,
      levels: [0],
      status: 'ready',
      media_type: 'audio',
    } as unknown as ProjectionMeta;

    async function openMapOf(mediaType: string): Promise<HTMLElement> {
      await settleZoneless(fixture);
      metaSubject.next({ ...ready, media_type: mediaType });
      await settleZoneless(fixture);
      return fixture.nativeElement as HTMLElement;
    }

    it("sits in a Face dataset's toolbar, and opens that dataset's People", async () => {
      const el = await openMapOf('face');
      const button = el.querySelector<HTMLButtonElement>('.browse-people');
      expect(button?.textContent?.trim()).toBe('People');
      button!.click();
      expect(navigate).toHaveBeenCalledWith(['/people', 'ds1']);
    });

    it('is not offered on any other dataset', async () => {
      const el = await openMapOf('image');
      expect(el.querySelector('.browse-people')).toBeNull();
    });

    it('is not offered on a subset map, which People is not about', async () => {
      query = { subset: '1' };
      subsetHandoff = { datasetId: 'ds1', ids: [1, 2] };
      await openMapOf('face');
      expect(fixture.componentInstance.peopleOffered()).toBe(false);
    });
  });

  // #5741: a map without signposts (every image map) shows no signpost
  // toggle, rather than a disabled one saying none are available.
  describe('the signpost toggle (#5741)', () => {
    const ready = {
      projection_id: 'p1',
      bounds: [0, 0, 1, 1],
      base_radius: 1,
      tile_span: 1,
      point_count: 12,
      levels: [0],
      status: 'ready',
      media_type: 'audio',
    } as unknown as ProjectionMeta;
    const sign = { level: 0, x: 0.5, y: 0.5, text: 'birdsong', score: 1, source: 'keyphrase' };

    async function openMap(meta: Partial<ProjectionMeta>, signs: unknown[]): Promise<HTMLElement> {
      TestBed.inject(ProjectionApiService).getLabels = vi.fn(() =>
        of({ status: 'ready', projection_id: 'p1', labels: signs }),
      ) as unknown as ProjectionApiService['getLabels'];
      await settleZoneless(fixture);
      metaSubject.next({ ...ready, ...meta } as ProjectionMeta);
      await settleZoneless(fixture);
      expect(fixture.componentInstance.status()).toBe('ready');
      return fixture.nativeElement as HTMLElement;
    }

    it('is not shown on a map with no signposts', async () => {
      const el = await openMap({ media_type: 'image', has_labels: false }, []);
      expect(el.querySelector('.browse-signposts')).toBeNull();
      expect(el.querySelector('[title="No signposts are available for this map"]')).toBeNull();
    });

    it('is shown, and toggles the signs, on a map that has them', async () => {
      const el = await openMap({ has_labels: true }, [sign]);
      const button = el.querySelector<HTMLButtonElement>('.browse-signposts button');
      expect(button).not.toBeNull();
      expect(button!.disabled).toBe(false);
      expect(button!.title).toBe('Hide region signposts');

      button!.click();
      await settleZoneless(fixture);
      expect(fixture.componentInstance.signposts()).toBe(false);
      expect(button!.title).toBe('Show region signposts');
    });
  });

  describe('Rebuild Map (#5615)', () => {
    const ready = {
      projection_id: 'p1',
      bounds: [0, 0, 1, 1],
      base_radius: 1,
      tile_span: 1,
      point_count: 12,
      levels: [0],
      status: 'ready',
      media_type: 'audio',
    } as unknown as ProjectionMeta;

    /** Open the map on its freshly fit layout. */
    async function openMap(): Promise<HTMLElement> {
      await settleZoneless(fixture);
      metaSubject.next(ready);
      await settleZoneless(fixture);
      expect(fixture.componentInstance.status()).toBe('ready');
      return fixture.nativeElement as HTMLElement;
    }

    it("is never offered on a whole dataset's map, whose layout the server keeps fresh itself", async () => {
      const el = await openMap();
      expect(el.querySelector('.browse-reproject')).toBeNull();
    });

    it('comes once items have been verified away, and goes when the rebuilt map lands', async () => {
      query = { subset: '1' };
      subsetHandoff = { datasetId: 'ds1', ids: [1, 2, 3, 4] };
      const reprojectSubset = vi.fn(() => of({ status: 'building', job_id: 'j1' }));
      TestBed.inject(ProjectionApiService).reprojectSubset =
        reprojectSubset as unknown as ProjectionApiService['reprojectSubset'];
      const el = await openMap();
      // A fresh fit over exactly the items shown: nothing to rebuild.
      expect(el.querySelector('.browse-reproject')).toBeNull();

      // Verifying two away culls them in place; the survivors keep their slots.
      fixture.debugElement.injector.get(BrowseSelectionService).addAll([1, 2]);
      fixture.componentInstance.onVerify('bad');
      await settleZoneless(fixture);
      const button = el.querySelector<HTMLButtonElement>('.browse-reproject');
      expect(button?.textContent?.trim()).toBe('Rebuild Map');

      // The rebuild re-fits the survivors, and lands as a new layout with
      // nothing left to rebuild.
      button!.click();
      await settleZoneless(fixture);
      expect(reprojectSubset).toHaveBeenCalledWith([3, 4]);
      expect(fixture.componentInstance.status()).toBe('building');
      metaSubject.next({ ...ready, projection_id: 'p2' } as ProjectionMeta);
      await settleZoneless(fixture);
      expect(fixture.componentInstance.status()).toBe('ready');
      expect(el.querySelector('.browse-reproject')).toBeNull();
    });
  });

  describe("Toasty's hint ladder (#5360)", () => {
    const ready = {
      projection_id: 'p1',
      bounds: [0, 0, 1, 1],
      base_radius: 1,
      tile_span: 1,
      point_count: 12,
      levels: [0],
      status: 'ready',
      media_type: 'audio',
    } as unknown as ProjectionMeta;

    beforeEach(() => {
      // A write lands in the settings, as the real service's does, so a
      // recorded first use outlives its pending entry.
      TestBed.inject(SettingsStateService).update = vi.fn((changes) => {
        settingsValue.update((s) => ({ ...s, ...changes }) as AppSettings);
        return of(settingsValue()!);
      }) as unknown as SettingsStateService['update'];
    });

    /** Open a map of *mediaType* and take its cover off, as the canvas's first paint does. */
    async function openMap(mediaType = 'audio'): Promise<BrowseViewComponent> {
      await settleZoneless(fixture);
      metaSubject.next({ ...ready, media_type: mediaType } as ProjectionMeta);
      await settleZoneless(fixture);
      const component = fixture.componentInstance;
      component.onCanvasFirstView();
      await settleZoneless(fixture);
      return component;
    }

    /** The hint on screen: its id and what it says. */
    function shownHint(): { id: string; text: string } | null {
      const hints = fixture.debugElement.queryAll(By.directive(ToastyHintComponent));
      expect(hints.length).toBeLessThanOrEqual(1);
      if (hints.length === 0) return null;
      const hint = hints[0].componentInstance as ToastyHintComponent;
      const text = hints[0].nativeElement.querySelector('.toasty-hint__text').textContent;
      return { id: hint.hintId(), text: text.replace(/\s+/g, ' ').trim() };
    }

    it('walks through the map one feature at a time, each until its first use', async () => {
      const component = await openMap();
      expect(shownHint()).toEqual({
        id: 'browse-pan-zoom',
        text: 'This map shows your audio clips, with similar ones near each other. Drag to pan or wheel to zoom.',
      });
      expect(fixture.nativeElement.querySelector('.bin-popup-empty-hint')).not.toBeNull();

      // The zoom buttons move the map, as a drag or the wheel does.
      component.zoomIn();
      await settleZoneless(fixture);
      expect(shownHint()?.id).toBe('browse-thumbnail-size');

      component.bumpHexSize(1);
      await settleZoneless(fixture);
      expect(shownHint()?.id).toBe('browse-tile-details');
      // Toasty says what the empty details panel would.
      expect(fixture.nativeElement.querySelector('.bin-popup-empty-hint')).toBeNull();

      // Dismissed before it renders: the bin details' own fetches and scrolling
      // are theirs to test, not this ladder's.
      component.onCanvasContextMenu({ members: [3, 4], repId: 3, clientX: 0, clientY: 0, bounds: new DOMRect() });
      component.dismissContextMenu();
      await settleZoneless(fixture);
      expect(shownHint()).toEqual({ id: 'browse-select', text: 'Nothing is selected yet. Click a tile to add its items here.' });
      expect(fixture.nativeElement.querySelector('.bsp-empty')).toBeNull();

      fixture.debugElement.injector.get(BrowseSelectionService).addAll([3]);
      await settleZoneless(fixture);
      // A whole dataset's map has no verify rung: the ladder is done.
      expect(shownHint()).toBeNull();
      expect(settingsValue()?.used_features).toEqual([
        'browse-pan-zoom',
        'browse-thumbnail-size',
        'browse-tile-details',
        'browse-select',
      ]);
    });

    it('counts a wheel zoom on the canvas as moving the map', async () => {
      await openMap();
      fixture.nativeElement.querySelector('vt-browse-canvas canvas').dispatchEvent(new WheelEvent('wheel', { deltaY: -1 }));
      await settleZoneless(fixture);
      expect(settingsValue()?.used_features).toEqual(['browse-pan-zoom']);
    });

    it('shows nothing while the map is still under its cover', async () => {
      await settleZoneless(fixture);
      metaSubject.next(ready);
      await settleZoneless(fixture);
      expect(fixture.componentInstance.status()).toBe('ready');
      expect(shownHint()).toBeNull();
    });

    it('starts past the features used on an earlier visit', async () => {
      settingsValue.set({ used_features: ['browse-pan-zoom'] });
      await openMap();
      expect(shownHint()?.id).toBe('browse-thumbnail-size');
    });

    it('skips a rung the user hid without using its feature', async () => {
      settingsValue.set({ hidden_hints: ['browse-pan-zoom'] });
      await openMap();
      expect(shownHint()?.id).toBe('browse-thumbnail-size');
    });

    it('shows none while every hint is hidden, but still records a first use', async () => {
      settingsValue.set({ hide_all_hints: true });
      const component = await openMap();
      expect(shownHint()).toBeNull();
      component.onNavigated();
      expect(settingsValue()?.used_features).toEqual(['browse-pan-zoom']);
    });

    it('skips the thumbnail rung on a map of text, whose tiles show none', async () => {
      settingsValue.set({ used_features: ['browse-pan-zoom'] });
      await openMap('text');
      expect(shownHint()?.id).toBe('browse-tile-details');
    });

    it('ends a Tune map with Verified Bad, which a verify retires', async () => {
      query = { subset: '1' };
      subsetHandoff = { datasetId: 'ds1', ids: [1, 2, 3] };
      settingsValue.set({
        used_features: ['browse-pan-zoom', 'browse-thumbnail-size', 'browse-tile-details', 'browse-select'],
      });
      const component = await openMap();
      expect(shownHint()).toEqual({
        id: 'browse-verify',
        text: "These are your detector's matches. Select any that are wrong, then click Verified Bad.",
      });
      expect(fixture.nativeElement.querySelector('.bsp-empty')).toBeNull();

      fixture.debugElement.injector.get(BrowseSelectionService).addAll([2]);
      component.onVerify('bad');
      await settleZoneless(fixture);
      expect(shownHint()).toBeNull();
      expect(settingsValue()?.used_features).toContain('browse-verify');
    });
  });

  describe('Show in photo (#4750)', () => {
    it('renders the overlay the bin details or selection panel asked for, and Back closes it', async () => {
      await settleZoneless(fixture);
      expect(fixture.debugElement.query(By.directive(SourcePhotoModalStub))).toBeNull();

      sourcePhotoRequest.set({ mediaId: 7, fromName: 'Faces' });
      await settleZoneless(fixture);
      const overlay = fixture.debugElement.query(By.directive(SourcePhotoModalStub));
      expect((overlay.componentInstance as SourcePhotoModalStub).request()).toEqual({
        mediaId: 7,
        fromName: 'Faces',
      });

      (overlay.componentInstance as SourcePhotoModalStub).closed.emit();
      await settleZoneless(fixture);
      expect(closeSourcePhoto).toHaveBeenCalled();
      expect(fixture.debugElement.query(By.directive(SourcePhotoModalStub))).toBeNull();
    });

    it('closes the overlay when the view goes away, so it does not reopen over the next one', async () => {
      await settleZoneless(fixture);
      sourcePhotoRequest.set({ mediaId: 7, fromName: 'Faces' });
      fixture.destroy();
      expect(sourcePhotoRequest()).toBeNull();
    });
  });

  describe("a Find run's results (#4615)", () => {
    beforeEach(() => {
      query = { subset: '1', from: 'results', run: '_autofind_7' };
      subsetHandoff = { datasetId: 'ds1', ids: [1, 2] };
    });

    it('goes Back to the Dashboard and reopens those results, not to Tune', async () => {
      await settleZoneless(fixture);
      const component = fixture.componentInstance;
      expect(component.subset).toBe(true);
      expect(component.resultsRunId).toBe('_autofind_7');
      expect(component.backTarget).toBe('Find Results');

      component.back();
      expect(navigate).toHaveBeenCalledWith(['/dashboard']);
      await Promise.resolve();
      expect(openResults).toHaveBeenCalledWith('_autofind_7');
    });

    it('offers no verify actions and counts items, not positives', async () => {
      await settleZoneless(fixture);
      const component = fixture.componentInstance;
      expect(component.countNoun).toBe('items');
      expect(component.canVerify).toBe(false);
    });

    // Opened without the in-memory handoff (a reload, a new tab, a link
    // someone was sent), the map is rebuilt from the run the URL names (#5129).
    describe('without the handoff', () => {
      const run = {
        run_id: '_autofind_7',
        dataset_id: 'ds1',
        results: {
          owl: { hits: [{ id: 1 }, { id: 2 }], negative_hits: [{ id: 3 }] },
          wren: { hits: [{ id: 2 }], negative_hits: [] },
        },
      };
      let buildSubset: ReturnType<typeof vi.fn>;

      beforeEach(() => {
        subsetHandoff = null;
        getAutofindRun.mockImplementation(() => of(run));
        buildSubset = vi.fn(() => of({ status: 'building', job_id: 'j1' }));
        const api = TestBed.inject(ProjectionApiService);
        api.buildSubset = buildSubset as unknown as ProjectionApiService['buildSubset'];
      });

      it("lays out the run's Good rows, as its Browse button does", async () => {
        await settleZoneless(fixture);
        const component = fixture.componentInstance;
        expect(getAutofindRun).toHaveBeenCalledWith('_autofind_7', expect.anything());
        expect(component.subsetIds).toEqual([1, 2]);
        expect(component.status()).not.toBe('error');
        expect(component.backTarget).toBe('Find Results');

        metaSubject.next({ status: 'idle' } as ProjectionMeta);
        await settleZoneless(fixture);
        expect(buildSubset).toHaveBeenCalledWith([1, 2]);
      });

      it('lays out the rows the URL names', async () => {
        query = { ...query, sides: 'both' };
        await settleZoneless(fixture);
        expect(fixture.componentInstance.subsetIds).toEqual([1, 2, 3]);
      });

      it('says the results are gone when the server no longer keeps the run', async () => {
        getAutofindRun.mockImplementation(() => throwError(() => new HttpErrorResponse({ status: 404 })));
        await settleZoneless(fixture);
        const component = fixture.componentInstance;
        expect(component.status()).toBe('error');
        expect(component.errorMessage()).toContain('no longer available');
        expect(fixture.nativeElement.textContent).toContain('Run Find again');
      });

      it('asks for the run again on Retry', async () => {
        getAutofindRun.mockImplementation(() => throwError(() => new HttpErrorResponse({ status: 503 })));
        await settleZoneless(fixture);
        const component = fixture.componentInstance;
        expect(component.errorMessage()).toBe('Failed to load the Find results');

        getAutofindRun.mockImplementation(() => of(run));
        component.onBuild();
        await settleZoneless(fixture);
        expect(getAutofindRun).toHaveBeenCalledTimes(2);
        expect(component.subsetIds).toEqual([1, 2]);
      });

      it("lays out nothing from a run on another dataset", async () => {
        getAutofindRun.mockImplementation(() => of({ ...run, dataset_id: 'ds2' }));
        await settleZoneless(fixture);
        const component = fixture.componentInstance;
        expect(component.status()).toBe('error');
        expect(component.subsetIds).toEqual([]);
      });
    });

    it('says how to rebuild an expired Tune map, which names no run', async () => {
      query = { subset: '1' };
      subsetHandoff = null;
      await settleZoneless(fixture);
      expect(fixture.componentInstance.errorMessage()).toContain('Re-run Tune');
      expect(getAutofindRun).not.toHaveBeenCalled();
    });

    it('keeps Back to Tune for a Tune-view subset', async () => {
      query = { subset: '1' };
      await settleZoneless(fixture);
      const component = fixture.componentInstance;
      expect(component.resultsRunId).toBe('');
      expect(component.backTarget).toBe('Tune');
      expect(component.countNoun).toBe('positives');
      expect(component.canVerify).toBe(true);
    });
  });

  // The top bar names what the map shows, not the active pair where that
  // would mislead (#5734).
  describe('what the top bar names', () => {
    const pins = () => TestBed.inject(ContextBarService).pins();

    it('names no detector on a map of the dataset alone, whichever is active', async () => {
      await settleZoneless(fixture);
      expect(pins()).toEqual({ detector: { kind: 'none', why: expect.any(String) } });
    });

    it("leaves a Tune map's detector, the Tune session's, to the active pair", async () => {
      query = { subset: '1' };
      subsetHandoff = { datasetId: 'ds1', ids: [1, 2] };
      await settleZoneless(fixture);
      expect(pins()).toEqual({});
    });

    it("names a Find run's detectors, which the active one need not be", async () => {
      query = { subset: '1', from: 'results', run: '_autofind_7' };
      subsetHandoff = { datasetId: 'ds1', ids: [1, 2], detectors: ['Owl'] };
      await settleZoneless(fixture);
      expect(pins().detector).toEqual({ kind: 'label', label: 'Owl', why: 'Find results of Owl' });
      expect(pins().dataset).toBeUndefined();
    });

    it('says Multiple for a run of several detectors', async () => {
      query = { subset: '1', from: 'results', run: '_autofind_7' };
      subsetHandoff = { datasetId: 'ds1', ids: [1, 2], detectors: ['Owl', 'Wren'] };
      await settleZoneless(fixture);
      expect(pins().detector).toEqual({ kind: 'label', label: 'Multiple', why: 'Find results of Owl, Wren' });
    });

    it("reads a rebuilt map's detectors off its run", async () => {
      query = { subset: '1', from: 'results', run: '_autofind_7' };
      getAutofindRun.mockImplementation(() =>
        of({
          run_id: '_autofind_7',
          dataset_id: 'ds1',
          results: { owl: { detector_name: 'Owl', hits: [{ id: 1 }] }, wren: { hits: [], negative_hits: [{ id: 2 }] } },
        }),
      );
      await settleZoneless(fixture);
      expect(pins().detector).toEqual({ kind: 'label', label: 'Owl', why: 'Find results of Owl' });
    });

    it('names no detector once a rebuilt map finds its run gone', async () => {
      query = { subset: '1', from: 'results', run: '_autofind_7' };
      getAutofindRun.mockImplementation(() => throwError(() => new HttpErrorResponse({ status: 404 })));
      await settleZoneless(fixture);
      expect(pins().detector?.kind).toBe('none');
    });

    it('unpins when the view goes', async () => {
      await settleZoneless(fixture);
      fixture.destroy();
      expect(pins()).toEqual({});
    });

    describe("on a detector's positives", () => {
      // The returned function runs once this block's tests are done.
      beforeAll(() => {
        routeDatasetId = '__detpos__m7';
        return () => {
          routeDatasetId = 'ds1';
        };
      });

      it('names that detector, and no dataset', async () => {
        await settleZoneless(fixture);
        expect(pins().detector).toEqual({ kind: 'ids', ids: ['m7'], why: expect.any(String) });
        expect(pins().dataset).toEqual({ kind: 'label', label: 'Positives', why: expect.any(String) });
      });
    });
  });
});
