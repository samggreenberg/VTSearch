import { Component, inject, signal } from '@angular/core';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { HttpTestingController } from '@angular/common/http/testing';

import { PanelLayoutService } from './panel-layout.service';
import type { PanelSide } from './panel-hide-state.service';
import { SettingsStateService } from './settings-state.service';
import { configureZoneless } from '../testing/zoneless-testbed';
import { settleResource } from '../testing/settle-resource';
import { provideHttpTesting } from '../testing/test-providers';

/**
 * `PanelLayoutService` is what Train and Tune share for their side panels
 * (#5795). jsdom lays nothing out, so the host builds the layout by hand: a
 * `.layout` 1200px wide holding a `vt-left-panel` and a `vt-right-panel`, each
 * with a grid whose measured width is the panel's current width (the grid
 * fills its panel, as it does in the app). `snapPanelWidthToGridColumns` reads
 * the real DOM, so these specs exercise it rather than a stub.
 *
 * With an 80px goal column and the 4px gap, a 300px grid holds 3 columns and
 * pops to 249px; a 400px one holds 4 and pops to 333px.
 */
const LAYOUT_WIDTH = 1200;

@Component({
  selector: 'vt-panel-layout-host',
  standalone: true,
  template: '',
  providers: [PanelLayoutService],
})
class PanelLayoutHostComponent {
  readonly panels = inject(PanelLayoutService);
  readonly mediaType = signal('');
  readonly leftCollapsed = signal(false);
  readonly rightCollapsed = signal(false);
  readonly leftGrid = signal<unknown>(null);
  readonly rightGrid = signal<unknown>(null);
  readonly opened: PanelSide[] = [];
  readonly layout = document.createElement('div');

  constructor() {
    this.layout.getBoundingClientRect = () =>
      ({ left: 0, right: LAYOUT_WIDTH, width: LAYOUT_WIDTH }) as DOMRect;
    this.panels.attach({
      layout: () => this.layout,
      mediaType: this.mediaType,
      leftCollapsed: this.leftCollapsed,
      rightCollapsed: this.rightCollapsed,
      open: (side) => {
        this.opened.push(side);
        (side === 'left' ? this.leftCollapsed : this.rightCollapsed).set(false);
      },
      leftGrid: this.leftGrid,
      rightGrid: this.rightGrid,
    });
  }
}

describe('PanelLayoutService', () => {
  let fixture: ComponentFixture<PanelLayoutHostComponent>;
  let host: PanelLayoutHostComponent;
  let panels: PanelLayoutService;
  let httpMock: HttpTestingController;
  let settingsState: SettingsStateService;

  /** Put a grid with an 80px goal column in `side`'s panel, filling it. */
  function mountGrid(side: PanelSide, goalWidth = 80): HTMLElement {
    const panel = document.createElement(side === 'left' ? 'vt-left-panel' : 'vt-right-panel');
    const grid = document.createElement('div');
    grid.className = side === 'left' ? 'media-list grid-layout' : 'vote-list';
    grid.style.setProperty('--grid-goal-width', `${goalWidth}px`);
    grid.style.paddingLeft = '0px';
    grid.style.paddingRight = '0px';
    const width = () => (side === 'left' ? panels.leftWidth() : panels.rightWidth());
    Object.defineProperty(grid, 'clientWidth', { get: width });
    grid.getBoundingClientRect = () => ({ width: width() }) as DOMRect;
    panel.appendChild(grid);
    host.layout.appendChild(panel);
    return grid;
  }

  const cssWidth = (side: PanelSide) => host.layout.style.getPropertyValue(`--${side}-width`);
  const animating = () => host.layout.classList.contains('layout--animate-pop');

  /** Land a settings load through the production channel. */
  async function loadSettings(settings: Record<string, unknown>): Promise<void> {
    settingsState.load();
    TestBed.tick();
    httpMock.expectOne('/api/settings').flush(settings);
    await settleResource();
  }

  /** The PUTs sent so far, answered with what they asked for. */
  function puts(): unknown[] {
    return httpMock
      .match((req) => req.url === '/api/settings' && req.method === 'PUT')
      .map((req) => {
        req.flush({ ...settingsState.settingsSignal(), ...req.request.body });
        return req.request.body;
      });
  }

  /** Open on `type`: the view's `ngOnInit`, then its medias landing. */
  function open(type = 'audio'): void {
    panels.start();
    host.mediaType.set(type);
    panels.onMediasLoaded();
    TestBed.tick();
  }

  beforeEach(async () => {
    await configureZoneless({
      imports: [PanelLayoutHostComponent],
      providers: [...provideHttpTesting()],
    }).compileComponents();
    fixture = TestBed.createComponent(PanelLayoutHostComponent);
    host = fixture.componentInstance;
    panels = host.panels;
    httpMock = TestBed.inject(HttpTestingController);
    settingsState = TestBed.inject(SettingsStateService);
    // A real frame would run a snap poll whenever the spec yields; a spec that
    // wants frames installs its own.
    vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(1);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    httpMock.match(() => true).forEach((req) => {
      if (!req.cancelled) req.flush({});
    });
    fixture.destroy();
  });

  describe('saved widths', () => {
    const saved = {
      panel_pct_left: { audio: 300, image: 5000 },
      panel_pct_right: { audio: 250 },
    };

    it('restores the widths saved for the media type, clamped to the layout', async () => {
      await loadSettings(saved);
      open('audio');
      expect([panels.leftWidth(), panels.rightWidth()]).toEqual([300, 250]);
      expect([cssWidth('left'), cssWidth('right')]).toEqual(['300px', '250px']);

      // Left takes what the centre and the right leave it.
      host.mediaType.set('image');
      panels.onMediasLoaded();
      expect(panels.leftWidth()).toBe(LAYOUT_WIDTH - panels.DIVIDER_TOTAL - panels.CENTER_MIN - 250);
    });

    it('restores them when the settings land after the medias', async () => {
      open('audio');
      expect(panels.leftWidth()).toBe(260);
      await loadSettings(saved);
      expect([panels.leftWidth(), panels.rightWidth()]).toEqual([300, 250]);
    });

    it('saves a released width for the active media type, keeping the others', async () => {
      await loadSettings({ panel_pct_left: { audio: 300, image: 420 } });
      open('audio');
      panels.onResizeEnd('left', 512);
      // `image: 420` must survive: otherwise saving under audio would silently
      // discard the width the user set under image.
      expect(puts()).toEqual([{ panel_pct_left: { audio: 512, image: 420 } }]);
    });

    it('saves nothing before a media type is known', async () => {
      await loadSettings(saved);
      panels.start();
      panels.onResizeEnd('left', 512);
      expect(puts()).toEqual([]);
    });

    // With nothing loaded there is no dict to merge into, so a width saved then
    // would replace every other media type's saved width: it is dropped.
    it('saves nothing when the settings failed to load', async () => {
      settingsState.load();
      TestBed.tick();
      httpMock
        .expectOne('/api/settings')
        .flush({ message: 'boom' }, { status: 500, statusText: 'Internal Server Error' });
      await settleResource();
      open('audio');
      panels.onResizeEnd('left', 512);
      expect(puts()).toEqual([]);
    });
  });

  describe('the grid goal width', () => {
    it('follows the saved icon size for the media type, and falls back to M', async () => {
      await loadSettings({ grid_icon_size_left: { audio: 'L', image: 'XS', video: '' } });
      expect(panels.gridGoalWidthLeft()).toBe(80);
      host.mediaType.set('audio');
      expect(panels.gridGoalWidthLeft()).toBe(130);
      host.mediaType.set('image');
      expect(panels.gridGoalWidthLeft()).toBe(25);
      host.mediaType.set('video');
      expect(panels.gridGoalWidthLeft()).toBe(80);
    });
  });

  describe('dragging a divider', () => {
    beforeEach(async () => {
      await loadSettings({});
      open('audio');
      puts();
    });

    it('moves the panel live, then pops it tight to its grid on release, animated, and saves it', () => {
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      mountGrid('left');
      panels.onWidthChange('left', 300);
      expect(cssWidth('left')).toBe('300px');
      expect(animating()).toBe(false);

      panels.onResizeEnd('left', 300);
      expect(panels.leftWidth()).toBe(249);
      expect(cssWidth('left')).toBe('249px');
      expect(animating()).toBe(true);
      expect(puts()).toEqual([{ panel_pct_left: { audio: 249 } }]);

      // On for the one transition only, so the next drag is instant.
      vi.advanceTimersByTime(220);
      expect(animating()).toBe(false);
    });

    it('saves where the user left the divider when there is no grid to pop to', () => {
      panels.onResizeEnd('right', 333);
      expect(panels.rightWidth()).toBe(333);
      expect(puts()).toEqual([{ panel_pct_right: { audio: 333 } }]);
    });

    it('opens a folded side only once dragged out past the panel minimum', () => {
      host.leftCollapsed.set(true);
      expect(panels.leftExtent()).toBe(panels.COLLAPSED_WIDTH);
      expect(panels.leftMin()).toBe(panels.COLLAPSED_WIDTH);

      panels.onWidthChange('left', panels.LEFT_MIN - 1);
      panels.onResizeEnd('left', panels.LEFT_MIN - 1);
      expect(host.opened).toEqual([]);
      expect(panels.leftWidth()).toBe(260);
      expect(puts()).toEqual([]);

      panels.onWidthChange('left', panels.LEFT_MIN + 20);
      expect(host.opened).toEqual(['left']);
      expect(panels.leftWidth()).toBe(panels.LEFT_MIN + 20);
      expect(panels.leftMin()).toBe(panels.LEFT_MIN);
    });
  });

  describe('the on-load snap', () => {
    it('snaps both panels tight, after restoring the saved widths and without animating', async () => {
      await loadSettings({ panel_pct_left: { audio: 400 }, panel_pct_right: { audio: 300 } });
      mountGrid('left');
      mountGrid('right');
      open('audio');
      // Snapped from the restored 400 (4 columns), not from the opening 260.
      expect(panels.leftWidth()).toBe(333);
      expect(panels.rightWidth()).toBe(249);
      expect(animating()).toBe(false);
      expect(puts()).toEqual([{ panel_pct_left: { audio: 333 } }, { panel_pct_right: { audio: 249 } }]);
      // Their echo restores what was already applied.
      TestBed.tick();
      expect([panels.leftWidth(), panels.rightWidth()]).toEqual([333, 249]);
    });

    it('runs once per arming: on entry, and again after a pair reload', async () => {
      await loadSettings({});
      const snap = vi.spyOn(
        panels as unknown as { snapWhenGridReady: (side: PanelSide, attempt?: number) => void },
        'snapWhenGridReady',
      );
      const started = () => snap.mock.calls.filter(([, attempt]) => !attempt).length;
      open('audio');
      expect(started()).toBe(2);
      panels.onMediasLoaded();
      expect(started()).toBe(2);
      panels.armSnapOnLoad();
      panels.onMediasLoaded();
      expect(started()).toBe(4);
    });

    // The zoneless scheduler asks for frames too, so these run every frame
    // queued rather than picking out the poll's.
    it('waits for the grid to lay out', async () => {
      await loadSettings({ panel_pct_left: { audio: 300 } });
      const frames: FrameRequestCallback[] = [];
      vi.spyOn(window, 'requestAnimationFrame').mockImplementation((cb) => frames.push(cb));
      open('audio');
      expect(panels.leftWidth()).toBe(300);

      mountGrid('left');
      for (const frame of frames.splice(0)) frame(0);
      expect(panels.leftWidth()).toBe(249);
    });

    it('leaves a snap owed when no grid turns up, and pays it when the grid mounts (#4347)', async () => {
      await loadSettings({ panel_pct_left: { audio: 300 } });
      const frames: FrameRequestCallback[] = [];
      vi.spyOn(window, 'requestAnimationFrame').mockImplementation((cb) => frames.push(cb));
      open('audio');
      while (frames.length) frames.shift()!(0);
      expect(panels.leftWidth()).toBe(300);

      mountGrid('left');
      host.leftGrid.set({});
      TestBed.tick();
      expect(panels.leftWidth()).toBe(249);
    });

    it('owes a folded side its snap without polling, and pays it when the side opens', async () => {
      await loadSettings({ panel_pct_right: { audio: 300 } });
      const frames: FrameRequestCallback[] = [];
      vi.spyOn(window, 'requestAnimationFrame').mockImplementation((cb) => frames.push(cb));
      const snap = vi.spyOn(
        panels as unknown as { snapWhenGridReady: (side: PanelSide, attempt?: number) => void },
        'snapWhenGridReady',
      );
      host.rightCollapsed.set(true);
      mountGrid('left');
      open('audio');
      for (const frame of frames.splice(0)) frame(0);
      expect(snap.mock.calls.filter(([side, attempt]) => side === 'right' && attempt)).toEqual([]);
      expect(panels.rightWidth()).toBe(300);

      // Its grid mounted while it is still folded: nothing to measure yet.
      mountGrid('right');
      host.rightGrid.set({});
      TestBed.tick();
      expect(panels.rightWidth()).toBe(300);

      host.rightCollapsed.set(false);
      TestBed.tick();
      expect(panels.rightWidth()).toBe(249);
    });
  });

  describe('the icon-size auto-pop', () => {
    let leftGrid: HTMLElement;

    beforeEach(async () => {
      await loadSettings({
        panel_pct_left: { audio: 300, image: 300 },
        grid_icon_size_left: { audio: 'M', image: 'L' },
      });
      open('audio');
      leftGrid = mountGrid('left');
      puts();
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    });

    /** Change the left icon size the way the settings modal does. */
    function setLeftIconSize(size: string, goalWidth: number): void {
      settingsState.update({ grid_icon_size_left: { audio: size, image: 'L' } }).subscribe();
      puts();
      // The left panel binds the new goal width onto its grid.
      leftGrid.style.setProperty('--grid-goal-width', `${goalWidth}px`);
      TestBed.tick();
    }

    it('pops the panel tight once the size has settled, animated', () => {
      setLeftIconSize('S', 50);
      vi.advanceTimersByTime(699);
      expect(panels.leftWidth()).toBe(300);
      vi.advanceTimersByTime(1);
      // 300px of 50px columns: 5 of them, 266px wide.
      expect(panels.leftWidth()).toBe(267);
      expect(animating()).toBe(true);
    });

    it('coalesces a flurry of size changes into one pop', () => {
      const pop = vi.spyOn(panels as unknown as { popTight: (side: PanelSide) => void }, 'popTight');
      setLeftIconSize('S', 50);
      vi.advanceTimersByTime(400);
      setLeftIconSize('L', 130);
      vi.advanceTimersByTime(400);
      expect(pop).not.toHaveBeenCalled();
      vi.advanceTimersByTime(300);
      expect(pop).toHaveBeenCalledTimes(1);
    });

    it('is dropped when the user grabs the divider', () => {
      setLeftIconSize('S', 50);
      panels.onWidthChange('left', 350);
      vi.advanceTimersByTime(1000);
      expect(panels.leftWidth()).toBe(350);
    });

    it('never fires on a media-type switch', () => {
      const pop = vi.spyOn(panels as unknown as { popTight: (side: PanelSide) => void }, 'popTight');
      host.mediaType.set('image');
      panels.onMediasLoaded();
      TestBed.tick();
      vi.advanceTimersByTime(1000);
      expect(pop).not.toHaveBeenCalled();
    });
  });
});
