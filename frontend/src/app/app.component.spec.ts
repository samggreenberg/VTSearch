import { Component } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { Router } from '@angular/router';

import { AppComponent } from './app.component';
import { provideRouter } from '@angular/router';
import { MediaStateService } from './services/media-state.service';
import { DatasetStateService } from './services/dataset-state.service';
import { AutopilotStateService } from './services/autopilot-state.service';
import { SettingsPanelService } from './services/settings-panel.service';
import { MetricsService } from './services/metrics.service';
import { provideZoneless } from './testing/zoneless-testbed';
import { provideHttpTesting } from './testing/test-providers';

@Component({ template: '' })
class BlankRouteComponent {}

describe('AppComponent', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [AppComponent],
      providers: [
        ...provideZoneless(),
        provideRouter([]),
        ...provideHttpTesting(),
      ],
    }).compileComponents();
  });

  it('should create the app', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    expect(app).toBeTruthy();
  });

  it(`should have the 'VTSearch' title`, () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    expect(app.title).toEqual('VTSearch');
  });

  it('should render header with title', () => {
    const fixture = TestBed.createComponent(AppComponent);
    TestBed.tick();
    const compiled = fixture.nativeElement as HTMLElement;
    // Branding is rendered as the logo image (alt text), not an <h1>.
    const logo = compiled.querySelector('header .header-logo') as HTMLImageElement;
    expect(logo.alt).toContain('VTSearch');
  });

  it('should render logo in header', () => {
    const fixture = TestBed.createComponent(AppComponent);
    TestBed.tick();
    const compiled = fixture.nativeElement as HTMLElement;
    const logo = compiled.querySelector('header .header-logo') as HTMLImageElement;
    expect(logo).toBeTruthy();
    expect(logo.src).toContain('logo.png');
    expect(logo.alt).toBe('VTSearch logo');
  });

  it('should render main content area with router outlet', () => {
    const fixture = TestBed.createComponent(AppComponent);
    TestBed.tick();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.main-content')).toBeTruthy();
  });

  it('should start with menu closed', () => {
    const fixture = TestBed.createComponent(AppComponent);
    expect(fixture.componentInstance.menuOpen).toBe(false);
  });

  it('should toggle menu open on burger button click', () => {
    const fixture = TestBed.createComponent(AppComponent);
    TestBed.tick();
    const btn = fixture.nativeElement.querySelector('.burger-btn') as HTMLElement;
    btn.click();
    expect(fixture.componentInstance.menuOpen).toBe(true);
  });

  it('should toggle menu closed on second burger button click', () => {
    const fixture = TestBed.createComponent(AppComponent);
    TestBed.tick();
    const btn = fixture.nativeElement.querySelector('.burger-btn') as HTMLElement;
    btn.click();
    btn.click();
    expect(fixture.componentInstance.menuOpen).toBe(false);
  });

  it('should close menu on document click', () => {
    const fixture = TestBed.createComponent(AppComponent);
    TestBed.tick();
    fixture.componentInstance.menuOpen = true;
    fixture.componentInstance.onDocumentClick(new Event('click'));
    expect(fixture.componentInstance.menuOpen).toBe(false);
  });

  it('should show the Recent sessions burger with an empty state when none exist', () => {
    const fixture = TestBed.createComponent(AppComponent);
    TestBed.tick();
    const dropdown = fixture.nativeElement.querySelector('.burger-dropdown') as HTMLElement;
    // The burger no longer duplicates the top-bar destinations; it is a
    // Recent-sessions menu, empty by default in the test harness.
    expect(dropdown.querySelector('.burger-section-header')?.textContent).toContain(
      'Recent sessions',
    );
    expect(dropdown.querySelectorAll('.burger-subitem').length).toBe(0);
    expect(dropdown.querySelector('.burger-status')?.textContent).toContain('No recent sessions');
  });

  it('should render the header icon buttons (Achievements, Help, Settings)', () => {
    const fixture = TestBed.createComponent(AppComponent);
    TestBed.tick();
    const buttons = fixture.nativeElement.querySelectorAll('header .header-icon-btn');
    const labels = Array.from(buttons).map((b) => (b as HTMLElement).getAttribute('aria-label'));
    expect(labels).toEqual(['Achievements', 'Help', 'Settings']);
  });

  it('should disable the Dashboard logo/button on the Dashboard', () => {
    const fixture = TestBed.createComponent(AppComponent);
    fixture.componentInstance.isOffDashboard.set(false);
    TestBed.tick();
    const logo = fixture.nativeElement.querySelector('.logo-btn') as HTMLElement;
    const dashBtn = fixture.nativeElement.querySelector('.top-bar-btn') as HTMLButtonElement;
    expect(logo.classList).toContain('disabled');
    expect(dashBtn.disabled).toBe(true);
  });

  it('should enable the Dashboard logo/button off the Dashboard', () => {
    const fixture = TestBed.createComponent(AppComponent);
    fixture.componentInstance.isOffDashboard.set(true);
    TestBed.tick();
    const logo = fixture.nativeElement.querySelector('.logo-btn') as HTMLElement;
    const dashBtn = fixture.nativeElement.querySelector('.top-bar-btn') as HTMLButtonElement;
    expect(logo.classList).not.toContain('disabled');
    expect(dashBtn.disabled).toBe(false);
  });

  // People shows the dataset alone, as Browse does: the Dashboard button leads
  // back from it, and an incompatible (or absent) pair is no reason to hide it
  // behind the explainer (#5739).
  it('treats People as a view off the Dashboard that needs no detector', async () => {
    const fixture = TestBed.createComponent(AppComponent);
    const app = fixture.componentInstance;
    const router = TestBed.inject(Router);
    router.resetConfig([{ path: '**', component: BlankRouteComponent }]);

    // No pair is active: Train explains that, where People has no need to.
    await router.navigateByUrl('/label/ds1/det1');
    expect(app.showIncompatibleExplainer()).toBe(true);

    await router.navigateByUrl('/people/ds1');
    TestBed.tick();
    expect(app.isOffDashboard()).toBe(true);
    expect(app.showIncompatibleExplainer()).toBe(false);
    const logo = fixture.nativeElement.querySelector('.logo-btn') as HTMLElement;
    const dashBtn = fixture.nativeElement.querySelector('.top-bar-btn') as HTMLButtonElement;
    expect(logo.classList).not.toContain('disabled');
    expect(dashBtn.disabled).toBe(false);
    expect(dashBtn.title).toBe('Return to the Dashboard to manage datasets and detectors');

    await router.navigateByUrl('/dashboard');
    TestBed.tick();
    expect(dashBtn.disabled).toBe(true);
    expect(dashBtn.title).toBe('Already at the Dashboard');
  });

  it("shows Toasty's Autopilot hand-off under Dashboard in the Train view (#4680)", () => {
    const fixture = TestBed.createComponent(AppComponent);
    const autopilot = TestBed.inject(AutopilotStateService);
    autopilot.handoff.set({ kind: 'done', votes: 25 });
    TestBed.tick();
    // Not on the Train view: nothing to hand off from.
    expect(fixture.nativeElement.querySelector('header vt-toasty-hint')).toBeNull();

    fixture.componentInstance.isOffDashboard.set(true);
    TestBed.tick();
    const hint = fixture.nativeElement.querySelector('header vt-toasty-hint') as HTMLElement;
    const text = hint.textContent!.replace(/\s+/g, ' ');
    expect(text).toContain('Your detector is trained! Click Dashboard to put it to work');
    // What to do next, not why it's done: no scores or counts (#5143).
    expect(text).not.toMatch(/\d|F-beta|light/);
    // Voting on is allowed, but it is not the ask: "keep clicking to sharpen
    // it" named no point at which to stop (#5499).
    expect(text).toContain("You can keep voting, but you don't need to.");
    expect(text).not.toMatch(/sharpen|keep clicking/i);

    autopilot.handoff.set({ kind: 'all-labeled', votes: 40 });
    TestBed.tick();
    expect(fixture.nativeElement.querySelector('header vt-toasty-hint')?.textContent).toContain(
      "You've labeled everything!",
    );

    autopilot.handoff.set(null);
    TestBed.tick();
    expect(fixture.nativeElement.querySelector('header vt-toasty-hint')).toBeNull();
  });

  it('should not navigate to dashboard when disabled', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const router = TestBed.inject(Router);
    vi.spyOn(router, 'navigate').mockResolvedValue(true);
    fixture.componentInstance.isOffDashboard.set(false);
    fixture.componentInstance.onDashboard();
    expect(router.navigate).not.toHaveBeenCalled();
  });

  it('should navigate to dashboard when enabled', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const router = TestBed.inject(Router);
    vi.spyOn(router, 'navigate').mockResolvedValue(true);
    fixture.componentInstance.isOffDashboard.set(true);
    fixture.componentInstance.onDashboard();
    expect(router.navigate).toHaveBeenCalledWith(['/dashboard']);
    expect(fixture.componentInstance.menuOpen).toBe(false);
  });

  it('logs a view metrics event per distinct view, naming the /label route "train"', async () => {
    TestBed.createComponent(AppComponent);
    const logEvent = vi.spyOn(TestBed.inject(MetricsService), 'logEvent').mockImplementation(() => {});
    const router = TestBed.inject(Router);
    router.resetConfig([{ path: '**', component: BlankRouteComponent }]);
    for (const url of ['/browse/ds1', '/browse/ds2?zoom=2', '/label/ds1/det1', '/tune/ds1/det1', '/dashboard']) {
      await router.navigateByUrl(url);
    }
    const views = logEvent.mock.calls.map(([e]) => e).filter((e) => e.group === 'view');
    expect(views.map((e) => e.attributes?.['view'])).toEqual(['browse', 'train', 'tune', 'dashboard']);
  });

  it('should close menu on Escape keydown', () => {
    const fixture = TestBed.createComponent(AppComponent);
    TestBed.tick();
    fixture.componentInstance.menuOpen = true;
    const dropdown = fixture.nativeElement.querySelector('.burger-dropdown') as HTMLElement;
    const event = new KeyboardEvent('keydown', { key: 'Escape' });
    dropdown.dispatchEvent(event);
    expect(fixture.componentInstance.menuOpen).toBe(false);
  });

  it('should open Settings modal when Settings clicked', () => {
    const fixture = TestBed.createComponent(AppComponent);
    fixture.componentInstance.menuOpen = true;
    fixture.componentInstance.onSettings();
    expect(fixture.componentInstance.showSettings()).toBe(true);
    expect(fixture.componentInstance.menuOpen).toBe(false);
  });

  it('should set settingsViewTab from labeling media type', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const mediaState = TestBed.inject(MediaStateService);
    vi.spyOn(mediaState, 'mediasSignal').mockReturnValue([
      { id: 1, media_type: 'image' },
    ]);
    fixture.componentInstance.isOffDashboard.set(true);
    fixture.componentInstance.onSettings();
    expect(fixture.componentInstance.settingsViewTab()).toBe('image');
  });

  it('should set settingsViewTab from dashboard when all same media type', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const datasetState = TestBed.inject(DatasetStateService);
    vi.spyOn(datasetState, 'datasets', 'get').mockReturnValue([
      { id: 'd1', name: 'DS1', media_type: 'audio' },
      { id: 'd2', name: 'DS2', media_type: 'audio' },
    ]);
    vi.spyOn(datasetState, 'detectors', 'get').mockReturnValue([
      { id: 'm1', name: 'M1', media_type: 'audio' },
    ]);
    fixture.componentInstance.isOffDashboard.set(false);
    fixture.componentInstance.onSettings();
    expect(fixture.componentInstance.settingsViewTab()).toBe('audio');
  });

  it('should set empty settingsViewTab from dashboard when mixed media types', () => {
    const fixture = TestBed.createComponent(AppComponent);
    const datasetState = TestBed.inject(DatasetStateService);
    vi.spyOn(datasetState, 'datasets', 'get').mockReturnValue([
      { id: 'd1', name: 'DS1', media_type: 'audio' },
      { id: 'd2', name: 'DS2', media_type: 'image' },
    ]);
    vi.spyOn(datasetState, 'detectors', 'get').mockReturnValue([]);
    fixture.componentInstance.isOffDashboard.set(false);
    fixture.componentInstance.onSettings();
    expect(fixture.componentInstance.settingsViewTab()).toBe('');
  });

  describe('a SettingsPanelService request (#5344)', () => {
    it('opens Settings on the requested tab, with the importer when asked', () => {
      const fixture = TestBed.createComponent(AppComponent);
      const app = fixture.componentInstance;
      void TestBed.inject(SettingsPanelService).open({ tab: 'autofind', importer: true });
      expect(app.showSettings()).toBe(true);
      expect(app.settingsTab()).toBe('autofind');
      expect(app.settingsImporter()).toBe(true);
    });

    it('resolves on close, saying whether an import was applied', async () => {
      const fixture = TestBed.createComponent(AppComponent);
      const app = fixture.componentInstance;
      const session = TestBed.inject(SettingsPanelService).open({ tab: 'autofind' });
      app.onSettingsImported();
      app.onSettingsClosed();
      await expect(session).resolves.toEqual({ imported: true });
      expect(app.showSettings()).toBe(false);
    });

    it('does not carry its tab over to the next gear click', () => {
      const fixture = TestBed.createComponent(AppComponent);
      const app = fixture.componentInstance;
      void TestBed.inject(SettingsPanelService).open({ tab: 'autofind', importer: true });
      app.onSettingsClosed();
      app.onSettings();
      expect(app.settingsTab()).toBe('');
      expect(app.settingsImporter()).toBe(false);
    });
  });
});
