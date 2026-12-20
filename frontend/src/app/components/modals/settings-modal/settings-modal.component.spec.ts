import { ComponentFixture, TestBed } from '@angular/core/testing';

import { HttpTestingController, TestRequest } from '@angular/common/http/testing';
import { SettingsModalComponent } from './settings-modal.component';
import { SettingsStateService } from '../../../services/settings-state.service';
import { provideZoneless } from '../../../testing/zoneless-testbed';
import { settleZoneless } from '../../../testing/settle-resource';
import { provideHttpTesting } from '../../../testing/test-providers';

describe('SettingsModalComponent', () => {
  let component: SettingsModalComponent;
  let fixture: ComponentFixture<SettingsModalComponent>;
  let httpMock: HttpTestingController;
  let settingsState: SettingsStateService;

  const mockSettings = {
    volume: 50,
    theme: 'dark',
    show_animations: 'os',
    enrich_descriptions: false,
    calibrate_count: 50,
    calibration_fraction: 0.5,
    autopilot_top_greens: 3,
    autopilot_hard_reds: 3,
    autopilot_goal_diversity: 40,
  };

  const mockMediaTypes = {
    media_types: [
      { type_id: 'audio', name: 'Sound', icon: 'audio' },
      { type_id: 'image', name: 'Image', icon: 'image' },
    ],
  };

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [SettingsModalComponent],
      providers: [...provideZoneless(), ...provideHttpTesting()],
    }).compileComponents();

    fixture = TestBed.createComponent(SettingsModalComponent);
    component = fixture.componentInstance;
    httpMock = TestBed.inject(HttpTestingController);
    settingsState = TestBed.inject(SettingsStateService);
  });

  const PUT = { method: 'PUT', url: '/api/settings' };

  /** The settings the fake server holds. `answerPut` applies a PUT's keys to
   *  it and answers with all of it, as `PUT /api/settings` does. */
  let server: Record<string, unknown>;

  function answerPut(req: TestRequest = httpMock.expectOne(PUT)): void {
    server = { ...server, ...req.request.body };
    req.flush(structuredClone(server));
  }

  /** Another component writes settings while the modal is open, through the
   *  app's settings store, as a view does. */
  function writeElsewhere(changes: Record<string, unknown>): void {
    settingsState.update(changes).subscribe();
    answerPut();
  }

  // Minimal matchMedia stub so the "Browser motion" status line can be driven
  // in jsdom (which omits matchMedia). Mirrors the shape ThemeService's spec
  // uses: a matches flag plus a fire-change helper for the live listener.
  interface StubMediaQueryList {
    matches: boolean;
    media: string;
    addEventListener: (type: string, l: (e: MediaQueryListEvent) => void) => void;
    removeEventListener: (type: string, l: (e: MediaQueryListEvent) => void) => void;
    _listeners: Array<(e: MediaQueryListEvent) => void>;
    _fireChange: (matches: boolean) => void;
  }
  let originalMatchMedia: typeof window.matchMedia;
  function installMatchMedia(initialMatches: boolean): StubMediaQueryList {
    const stub: StubMediaQueryList = {
      matches: initialMatches,
      media: '(prefers-reduced-motion: reduce)',
      _listeners: [],
      addEventListener(_type, l) {
        this._listeners.push(l);
      },
      removeEventListener(_type, l) {
        this._listeners = this._listeners.filter((x) => x !== l);
      },
      _fireChange(matches: boolean) {
        this.matches = matches;
        this._listeners.forEach((l) => l({ matches } as MediaQueryListEvent));
      },
    };
    (window as unknown as { matchMedia: (q: string) => MediaQueryList }).matchMedia = () =>
      stub as unknown as MediaQueryList;
    return stub;
  }

  beforeEach(() => {
    originalMatchMedia = window.matchMedia;
  });

  afterEach(() => {
    httpMock.verify();
    (window as unknown as { matchMedia: typeof window.matchMedia }).matchMedia =
      originalMatchMedia;
  });

  // The first tick runs ngOnInit, which loads the app's settings store (what
  // the panes read) and fetches the media types and version itself. The
  // store's resource holds the fixture unstable until its GET is answered, so
  // answer that before settling; the plain GETs don't hold it. Settle again
  // afterwards so the resolved signals repaint. `extraSettings` layers keys
  // (e.g. the server-tier `solo_media_type`) on top of `mockSettings`.
  async function flushInit(extraSettings: Record<string, unknown> = {}): Promise<void> {
    // Deep-clone so what a test writes never leaks back into mockSettings.
    server = { ...structuredClone(mockSettings), ...extraSettings };
    TestBed.tick();
    httpMock.expectOne({ method: 'GET', url: '/api/settings' }).flush(structuredClone(server));
    await settleZoneless(fixture);
    // ngOnInit also refreshes HuggingFace sign-in status for the HuggingFace tab.
    httpMock
      .expectOne('/api/auth/huggingface/status')
      .flush({ configured: false, authenticated: false, username: '', scopes: '' });
    httpMock.expectOne('/api/media-types').flush(mockMediaTypes);
    httpMock.expectOne('/api/version').flush({ version: '2026-05-07T00:00:00Z' });
    await settleZoneless(fixture);
  }

  it('should create', async () => {
    await flushInit();
    expect(component).toBeTruthy();
  });

  it('should load settings on init', async () => {
    await flushInit();
    expect(component.settings().theme).toBe('dark');
    expect(component.loading()).toBe(false);
  });

  it('should load media types and set active view tab', async () => {
    await flushInit();
    expect(component.mediaTypes().length).toBe(2);
    expect(component.activeViewTab()).toBe('audio');
  });

  describe('the rail (#5246)', () => {
    const rail = () => (fixture.nativeElement as HTMLElement).querySelector('.side-tab-bar') as HTMLElement;

    it('opens on General and lists the panes in workflow order', async () => {
      await flushInit();
      expect(component.activeSettingsTab()).toBe('general');
      expect([...rail().querySelectorAll('.side-tab')].map((el) => el.textContent?.trim())).toEqual([
        'General',
        'Panels',
        'Import',
        'Browse Map',
        'Training',
        'AutoFind',
        'HuggingFace',
        'Server',
      ]);
    });

    it('sets the account and the read-only server values apart below a divider', async () => {
      await flushInit();
      const children = [...rail().children];
      const divider = children.findIndex((el) => el.classList.contains('side-tab-bar__divider'));
      expect(children.slice(divider + 1).map((el) => el.textContent?.trim())).toEqual(['HuggingFace', 'Server']);
    });

    it('titles each pane with its rail label', async () => {
      await flushInit();
      for (const tab of component.tabs) {
        component.activeSettingsTab.set(tab.id);
        await settleZoneless(fixture);
        // The panes' child components load their picker lists; their contents do not matter here.
        httpMock.match(() => true).forEach((req) => req.flush('', { status: 500, statusText: 'unused' }));
        await settleZoneless(fixture);
        // Its own text only: a trailing hint icon draws a "?" of its own.
        const heading = (fixture.nativeElement as HTMLElement).querySelector('.settings-panel h3');
        expect(heading?.firstChild?.textContent?.trim()).toBe(tab.label);
      }
    });
  });

  describe('the Server tab blur rules (#5691)', () => {
    const blurRow = () =>
      [...(fixture.nativeElement as HTMLElement).querySelectorAll('.form-group')].find((el) =>
        el.querySelector('.form-label')?.textContent?.startsWith('Blur rules:'),
      ) as HTMLElement;

    async function openServer(extraSettings: Record<string, unknown>): Promise<void> {
      await flushInit(extraSettings);
      component.activeSettingsTab.set('server');
      await settleZoneless(fixture);
    }

    it('lists each rule as a phrase, in the operator order', async () => {
      await openServer({
        blur_rules: [
          { field: 'Porn', op: '>=', value: 0.8 },
          { field: 'Gore', op: 'truthy' },
          { field: 'Rating', op: 'in', value: ['R', 'X'] },
        ],
      });
      expect([...blurRow().querySelectorAll('.server-list li')].map((li) => li.textContent?.trim())).toEqual([
        'Porn >= 0.8',
        'Gore is truthy',
        'Rating in R, X',
      ]);
    });

    it('says None when the server has no rules', async () => {
      await openServer({ blur_rules: [] });
      expect(blurRow().querySelector('.server-value--empty')?.textContent?.trim()).toBe('None');
    });
  });

  describe('the Server tab Compress row', () => {
    const compressValue = () =>
      [...(fixture.nativeElement as HTMLElement).querySelectorAll('.form-group')]
        .find((el) => el.querySelector('.form-label')?.textContent?.startsWith('Compress Browse maps:'))
        ?.querySelector('.server-value')
        ?.textContent?.trim();

    it.each([
      [{}, 'Off'],
      [{ projection_compress: 'off' }, 'Off'],
      [{ projection_compress: 'mostly' }, 'Mostly (grid with gaps)'],
      [{ projection_compress: 'fully' }, 'Fully (solid grid)'],
    ])('shows %o as %s', async (extraSettings, shown) => {
      await flushInit(extraSettings);
      component.activeSettingsTab.set('server');
      await settleZoneless(fixture);
      expect(compressValue()).toBe(shown);
    });
  });

  describe('the Server tab signpost labeler row (#5797)', () => {
    const labelerValue = () =>
      [...(fixture.nativeElement as HTMLElement).querySelectorAll('.form-group')]
        .find((el) => el.querySelector('.form-label')?.textContent?.startsWith('Name Browse regions with:'))
        ?.querySelector('.server-value')
        ?.textContent?.trim();

    it.each([
      [{}, 'Keyphrases'],
      [{ browse_labeler: 'keyphrase', browse_llm_model: 'qwen2.5-7b' }, 'Keyphrases'],
      [{ browse_labeler: 'llm', browse_llm_model: '' }, 'LLM (no model set: using keyphrases)'],
      [
        { browse_labeler: 'llm', browse_llm_provider: 'ollama', browse_llm_model: 'llama3.2' },
        'LLM: llama3.2 (ollama)',
      ],
    ])('shows %o as %s', async (extraSettings, shown) => {
      await flushInit(extraSettings);
      component.activeSettingsTab.set('server');
      await settleZoneless(fixture);
      expect(labelerValue()).toBe(shown);
    });
  });

  describe('the per-type tab bars (#5106)', () => {
    const tabNames = () =>
      Array.from(fixture.nativeElement.querySelectorAll('.view-tab') as NodeListOf<HTMLElement>).map((el) =>
        el.textContent?.trim(),
      );
    // Scroll Style's bar, on the Panels pane.
    async function openPanels(): Promise<void> {
      component.activeSettingsTab.set('panels');
      await settleZoneless(fixture);
    }

    it('offers a tab per registered type on a server open to every type', async () => {
      await flushInit();
      await openPanels();
      expect(component.tabMediaTypes().map((mt) => mt.type_id)).toEqual(['audio', 'image']);
      expect(tabNames()).toEqual(['Sound', 'Image']);
    });

    it('drops the bar on a server locked to one type, and settles on that type', async () => {
      await flushInit({ solo_media_type: 'image' });
      await openPanels();
      expect(component.tabMediaTypes().map((mt) => mt.type_id)).toEqual(['image']);
      expect(component.activeViewTab()).toBe('image');
      expect(component.activeBrowseTab()).toBe('image');
      expect(tabNames()).toEqual([]);
      // The bar goes; the lone type's Left Side / Right Side controls stay.
      expect(fixture.nativeElement.querySelectorAll('.view-side-section').length).toBe(2);
    });

    it('keeps every tab when the lock names a type the registry lacks', async () => {
      await flushInit({ solo_media_type: 'video' });
      expect(component.tabMediaTypes().map((mt) => mt.type_id)).toEqual(['audio', 'image']);
    });
  });

  it('should update theme and save', async () => {
    await flushInit();
    component.onThemeChange('light');
    expect(component.settings().theme).toBe('light');
    // onThemeChange persists twice: ThemeService.setTheme issues its own
    // PUT /api/settings, and save() issues another.
    const reqs = httpMock.match(PUT);
    expect(reqs.length).toBe(2);
    reqs.forEach((r) => answerPut(r));
    expect(component.settings().theme).toBe('light');
  });

  it('should toggle boolean setting and save', async () => {
    await flushInit();
    component.onToggle('show_metadata', false);
    expect(component.settings().show_metadata).toBe(false);
    answerPut();
    expect(component.settings().show_metadata).toBe(false);
  });

  it('should update the Show Animations pulldown and save', async () => {
    await flushInit();
    component.onAnimationModeChange('show');
    expect(component.settings().show_animations).toBe('show');
    answerPut();
  });

  it('should update the RAM / Disk bars pulldown and save (#4227)', async () => {
    await flushInit();
    component.onUsageBarsModeChange('view');
    expect(component.settings().show_usage_bars).toBe('view');
    const req = httpMock.expectOne(PUT);
    expect(req.request.body).toEqual({ show_usage_bars: 'view' });
    answerPut(req);
  });

  it("hides all of Toasty's hints, then shows them all again (#4680)", async () => {
    await flushInit();
    expect(component.noHintsHidden()).toBe(true);
    expect(component.allHintsHidden()).toBe(false);

    component.onHideAllHints();
    let req = httpMock.expectOne(PUT);
    expect(req.request.body).toEqual({ hide_all_hints: true });
    answerPut(req);
    expect(component.allHintsHidden()).toBe(true);

    // Show All also brings back the hints hidden one at a time, and the ones
    // a feature's first use retired (#5360). HintsService writes those.
    writeElsewhere({ hidden_hints: ['train'], used_features: ['browse-pan-zoom'] });
    component.onShowAllHints();
    req = httpMock.expectOne(PUT);
    expect(req.request.body).toEqual({ hide_all_hints: false, hidden_hints: [], used_features: [] });
    answerPut(req);
    expect(component.noHintsHidden()).toBe(true);
  });

  it('enables Show All once a tried feature has retired its hint (#5360)', async () => {
    await flushInit();
    expect(component.noHintsHidden()).toBe(true);
    // Retired while the modal is open, by a first use elsewhere (#5823).
    writeElsewhere({ used_features: ['browse-pan-zoom'] });
    expect(component.noHintsHidden()).toBe(false);
  });

  it("disables Show All while no hint is hidden and Hide All once they all are (#4680)", async () => {
    await flushInit();
    component.activeSettingsTab.set('general');
    await settleZoneless(fixture);
    const buttons = () =>
      [...(fixture.nativeElement as HTMLElement).querySelectorAll('.hint-buttons button')] as HTMLButtonElement[];
    expect(buttons().map((b) => [b.textContent?.trim(), b.disabled])).toEqual([
      ['Hide All', false],
      ['Show All', true],
    ]);

    buttons()[0].click();
    answerPut();
    await settleZoneless(fixture);
    expect(buttons().map((b) => b.disabled)).toEqual([true, false]);
  });

  it('should show "Default" in the RAM / Disk bars pulldown when the setting is unset', async () => {
    await flushInit();
    component.activeSettingsTab.set('general');
    await settleZoneless(fixture);
    const select = (fixture.nativeElement as HTMLElement).querySelector('#setting-usage-bars') as HTMLSelectElement;
    expect([...select.options].map((o) => o.textContent?.trim())).toEqual(['Hide', 'Default', 'View']);
    expect(select.value).toBe('default');
  });

  it('should save the AutoFind tab\'s command-line delete checkbox (#4674)', async () => {
    await flushInit();
    component.activeSettingsTab.set('autofind');
    await settleZoneless(fixture);
    // The tab's exporter picker loads its list on init.
    httpMock.expectOne('/api/exporters').flush([]);
    await settleZoneless(fixture);
    const box = [...(fixture.nativeElement as HTMLElement).querySelectorAll('.checkbox-row')]
      .find((row) => row.textContent?.includes('Delete the dataset after AutoFind'))
      ?.querySelector('input[type="checkbox"]') as HTMLInputElement;
    // Off by default: the CLI keeps what it imports unless the user opts in.
    expect(box.checked).toBe(false);
    box.click();
    await settleZoneless(fixture);
    expect(component.settings().autofind_cli_delete_dataset).toBe(true);
    const req = httpMock.expectOne(PUT);
    expect(req.request.body).toEqual({ autofind_cli_delete_dataset: true });
    answerPut(req);
  });

  describe('alert switches (#5170)', () => {
    function checkbox(label: string): HTMLInputElement | undefined {
      return [...(fixture.nativeElement as HTMLElement).querySelectorAll('.checkbox-row')]
        .find((row) => row.textContent?.includes(label))
        ?.querySelector('input[type="checkbox"]') as HTMLInputElement | undefined;
    }

    async function openTab(tab: 'import' | 'autofind', extraSettings: Record<string, unknown>): Promise<void> {
      await flushInit(extraSettings);
      component.activeSettingsTab.set(tab);
      await settleZoneless(fixture);
      // Each tab loads its picker lists on init; what they hold does not matter here.
      httpMock.match(() => true).forEach((req) => req.flush('', { status: 500, statusText: 'unused' }));
      await settleZoneless(fixture);
    }

    it('offers import alerts only on a server with import hooks', async () => {
      await openTab('import', { import_hooks_configured: false, import_alerts_enabled: true });
      expect(checkbox('Alert me when an import finishes')).toBeUndefined();
    });

    it('saves the import-alerts checkbox', async () => {
      await openTab('import', { import_hooks_configured: true, import_alerts_enabled: true });
      const box = checkbox('Alert me when an import finishes') as HTMLInputElement;
      expect(box.checked).toBe(true);
      box.click();
      await settleZoneless(fixture);
      const req = httpMock.expectOne(PUT);
      expect(req.request.body).toEqual({ import_alerts_enabled: false });
      answerPut(req);
    });

    it('offers to pause the AutoFind export only with an exporter picked', async () => {
      await openTab('autofind', { autofind_exporter: '', autofind_export_enabled: true });
      expect(checkbox('Export results when AutoFind finishes')).toBeUndefined();
    });

    it('pauses the AutoFind export and keeps the exporter', async () => {
      await openTab('autofind', { autofind_exporter: 'email_smtp', autofind_export_enabled: true });
      const box = checkbox('Export results when AutoFind finishes') as HTMLInputElement;
      expect(box.checked).toBe(true);
      box.click();
      await settleZoneless(fixture);
      const req = httpMock.expectOne(PUT);
      expect(req.request.body).toEqual({ autofind_export_enabled: false });
      answerPut(req);
      expect(server['autofind_exporter']).toBe('email_smtp');
    });
  });

  it('offers no signpost controls on the Image tab, whose maps carry none (#5741)', async () => {
    await flushInit();
    expect(component.browseTabHasSignposts('image')).toBe(false);
    expect(component.browseTabHasCaptioner('image')).toBe(false);
    expect(component.browseTabHasSignposts('audio')).toBe(true);
    expect(component.browseTabHasCaptioner('audio')).toBe(true);
  });

  it('should default the Graphics pulldown to auto when the setting is unset', async () => {
    await flushInit();
    expect(component.browseGraphics).toBe('auto');
  });

  it('should update the Graphics pulldown and save', async () => {
    await flushInit();
    component.onBrowseGraphicsChange('reduced');
    expect(component.settings().browse_graphics).toBe('reduced');
    expect(component.browseGraphics).toBe('reduced');
    answerPut();
  });

  it('should fall back to auto for an unrecognized stored Graphics value', async () => {
    // The guard exists for a settings file hand-edited (or written by a newer
    // build) with a mode this client doesn't know.
    await flushInit({ browse_graphics: 'turbo' });
    expect(component.browseGraphics).toBe('auto');
  });

  it('should update number setting and save', async () => {
    await flushInit();
    component.onNumberChange('calibrate_count', 100);
    expect(component.settings().calibrate_count).toBe(100);
    answerPut();
    expect(component.settings().calibrate_count).toBe(100);
  });

  it('bounds Rounds to what the server accepts (#5246)', async () => {
    await flushInit();
    component.activeSettingsTab.set('training');
    await settleZoneless(fixture);
    // calibrate_count is the number of hold-out rounds, clamped to 1..100 by
    // the server; it was once offered from 0 as an item count.
    const input = (fixture.nativeElement as HTMLElement).querySelector('#setting-calibrate-count') as HTMLInputElement;
    expect([input.min, input.max]).toEqual(['1', '100']);
  });

  it('should reset to defaults after confirmation', async () => {
    await flushInit();
    vi.spyOn(component['dialog'], 'confirmDestructiveWithEscape').mockReturnValue(Promise.resolve('confirm'));
    component.resetDefaults();
    // Drain the confirm() promise continuation that issues the GET.
    await new Promise<void>((resolve) => setTimeout(resolve));
    httpMock.expectOne('/api/settings/defaults').flush({ ...mockSettings, theme: 'light', calibrate_count: 10 });
    // Applying the defaults persists twice: ThemeService.setTheme PUTs the
    // new theme, and save() PUTs every default.
    const reqs = httpMock.match(PUT);
    expect(reqs.length).toBe(2);
    expect(reqs[1].request.body).toEqual({ ...mockSettings, theme: 'light', calibrate_count: 10 });
    reqs.forEach((r) => answerPut(r));
    expect(component.settings().theme).toBe('light');
    expect(component.settings().calibrate_count).toBe(10);
  });

  it('should not reset when confirmation is declined', async () => {
    await flushInit();
    vi.spyOn(component['dialog'], 'confirmDestructiveWithEscape').mockReturnValue(Promise.resolve('cancel'));
    component.resetDefaults();
    await new Promise<void>((resolve) => setTimeout(resolve));
    httpMock.expectNone('/api/settings/defaults');
  });

  it('should open the exporter and skip reset when the escape hatch is chosen', async () => {
    await flushInit();
    vi.spyOn(component['dialog'], 'confirmDestructiveWithEscape').mockReturnValue(Promise.resolve('escape'));
    expect(component.showExporterModal()).toBe(false);
    component.resetDefaults();
    // The choice lands after an `await`, where only a signal write gets the
    // modal on screen (#5794): assert on the DOM, with no forced render. Two
    // macrotasks: the confirm continuation, then the change detection it
    // scheduled. (`settleZoneless` would wait on the exporter list below.)
    await new Promise<void>((resolve) => setTimeout(resolve));
    await new Promise<void>((resolve) => setTimeout(resolve));
    expect(component.showExporterModal()).toBe(true);
    expect((fixture.nativeElement as HTMLElement).querySelector('vt-settings-exporter-modal')).toBeTruthy();
    httpMock.expectOne('/api/settings-exporters').flush([]);
    httpMock.expectNone('/api/settings/defaults');
  });

  it('should use preselectedViewTab when valid', async () => {
    fixture.componentRef.setInput('preselectedViewTab', 'image');
    await flushInit();
    expect(component.activeViewTab()).toBe('image');
    expect(component.activeSettingsTab()).toBe('general');
  });

  describe('opened for a purpose (#5344)', () => {
    it('opens on initialTab', async () => {
      fixture.componentRef.setInput('initialTab', 'autofind');
      await flushInit();
      expect(component.activeSettingsTab()).toBe('autofind');
      expect((fixture.nativeElement as HTMLElement).querySelector('vt-auto-find-settings')).toBeTruthy();
      // The AutoFind pane lists the exporters it offers.
      httpMock.expectOne('/api/exporters').flush([]);
    });

    it('opens with the settings importer up when startWithImporter is set', async () => {
      fixture.componentRef.setInput('startWithImporter', true);
      // The importer's list is a resource, which holds the fixture unstable
      // until it lands, so answer it before flushInit settles.
      TestBed.tick();
      httpMock.expectOne('/api/settings-importers').flush([]);
      await flushInit();
      expect(component.showImporterModal).toBe(true);
      expect((fixture.nativeElement as HTMLElement).querySelector('vt-settings-importer-modal')).toBeTruthy();
    });

    it('emits imported as soon as an import is applied', async () => {
      await flushInit();
      const imported = vi.fn();
      component.imported.subscribe(imported);
      component.onImportComplete();
      expect(imported).toHaveBeenCalledTimes(1);
      // The modal fetches the imported theme to apply it; with none in the
      // answer, it doesn't save one back.
      httpMock.expectOne({ method: 'GET', url: '/api/settings' }).flush({ volume: 50 });
    });
  });

  it('should ignore preselectedViewTab when not in mediaTypes', async () => {
    fixture.componentRef.setInput('preselectedViewTab', 'video');
    await flushInit();
    expect(component.activeViewTab()).toBe('audio');
  });

  it('should ignore empty preselectedViewTab', async () => {
    fixture.componentRef.setInput('preselectedViewTab', '');
    await flushInit();
    expect(component.activeViewTab()).toBe('audio');
  });

  it('should emit closed on close', async () => {
    await flushInit();
    vi.spyOn(component.closed, 'emit');
    component.close();
    expect(component.closed.emit).toHaveBeenCalled();
  });

  it('reports browser motion as allowed when matchMedia is unavailable', async () => {
    (window as unknown as { matchMedia: unknown }).matchMedia = undefined;
    await flushInit();
    expect(component.browserBlocksMotion()).toBe(false);
  });

  it('reports browser motion as blocked when the OS prefers reduced motion', async () => {
    installMatchMedia(true);
    await flushInit();
    expect(component.browserBlocksMotion()).toBe(true);
  });

  it('updates the status live when the OS preference flips', async () => {
    const stub = installMatchMedia(false);
    await flushInit();
    expect(component.browserBlocksMotion()).toBe(false);

    stub._fireChange(true);
    expect(component.browserBlocksMotion()).toBe(true);

    stub._fireChange(false);
    expect(component.browserBlocksMotion()).toBe(false);
  });

  it('removes the matchMedia listener on destroy', async () => {
    const stub = installMatchMedia(false);
    await flushInit();
    expect(stub._listeners.length).toBe(1);
    component.ngOnDestroy();
    expect(stub._listeners.length).toBe(0);
  });

  it('should handle init error gracefully', async () => {
    TestBed.tick();
    httpMock.expectOne({ method: 'GET', url: '/api/settings' }).flush({}, { status: 500, statusText: 'Error' });
    await settleZoneless(fixture);
    httpMock
      .expectOne('/api/auth/huggingface/status')
      .flush({ configured: false, authenticated: false, username: '', scopes: '' });
    httpMock.expectOne('/api/media-types').flush({ media_types: [] });
    httpMock.expectOne('/api/version').flush({ version: '2026-05-07T00:00:00Z' });
    await settleZoneless(fixture);
    expect(component.loading()).toBe(false);
    expect(component.error()).toBe('Failed to load settings');
  });

  it('says so when the media types fail to load', async () => {
    TestBed.tick();
    httpMock.expectOne({ method: 'GET', url: '/api/settings' }).flush(structuredClone(mockSettings));
    await settleZoneless(fixture);
    httpMock
      .expectOne('/api/auth/huggingface/status')
      .flush({ configured: false, authenticated: false, username: '', scopes: '' });
    // Answer the version first: an error ends the forkJoin and cancels it.
    httpMock.expectOne('/api/version').flush({ version: '2026-05-07T00:00:00Z' });
    httpMock.expectOne('/api/media-types').flush({}, { status: 500, statusText: 'Error' });
    await settleZoneless(fixture);
    expect(component.loading()).toBe(false);
    expect(component.error()).toBe('Failed to load settings');
  });

  describe('saves only what it changed, over the live settings (#5823)', () => {
    it('leaves a key another component wrote while it was open alone', async () => {
      await flushInit({ panel_pct_left: { image: 332 } });
      // The view pops its panel tight and saves the width.
      writeElsewhere({ panel_pct_left: { image: 214 } });
      component.onGridIconSizeChange('grid_icon_size_right', 'image', 'L');
      const req = httpMock.expectOne(PUT);
      expect(req.request.body).toEqual({ grid_icon_size_right: { image: 'L' } });
      answerPut(req);
      expect(settingsState.settingsSignal()?.panel_pct_left).toEqual({ image: 214 });
    });

    it('merges a per-type change into the dict as another component left it', async () => {
      await flushInit({ grid_icon_size_left: { audio: 'M', image: 'M' } });
      writeElsewhere({ grid_icon_size_left: { audio: 'S', image: 'M' } });
      component.onGridIconSizeChange('grid_icon_size_left', 'image', 'L');
      const req = httpMock.expectOne(PUT);
      expect(req.request.body).toEqual({ grid_icon_size_left: { audio: 'S', image: 'L' } });
      answerPut(req);
    });

    it('shows what another component wrote while it was open', async () => {
      await flushInit({ grid_icon_size_left: { audio: 'M' } });
      component.activeSettingsTab.set('panels');
      await settleZoneless(fixture);
      const select = () =>
        (fixture.nativeElement as HTMLElement).querySelector('#setting-grid-icon-left') as HTMLSelectElement;
      expect(select().value).toBe('M');
      writeElsewhere({ grid_icon_size_left: { audio: 'XS' } });
      await settleZoneless(fixture);
      expect(select().value).toBe('XS');
    });

    it('finishes a save the modal closed on, and the app adopts the answer', async () => {
      await flushInit({ grid_icon_size_left: { image: 'L' } });
      component.onGridIconSizeChange('grid_icon_size_left', 'image', 'XS');
      fixture.destroy();
      const req = httpMock.expectOne(PUT);
      expect(req.cancelled).toBe(false);
      answerPut(req);
      expect(settingsState.settingsSignal()?.grid_icon_size_left).toEqual({ image: 'XS' });
      // Nothing of the closed modal's own is touched.
      expect(component.savedVisible()).toBe(false);
    });

    it('puts the stored value back when a save fails', async () => {
      await flushInit();
      component.onNumberChange('calibrate_count', 60);
      expect(component.settings().calibrate_count).toBe(60);
      httpMock.expectOne(PUT).flush({ message: 'nope' }, { status: 400, statusText: 'Bad Request' });
      expect(component.settings().calibrate_count).toBe(50);
      expect(component.error()).toBe('Failed to save settings');
    });

    it("keeps a newer change on show when an older one's answer lands", async () => {
      await flushInit();
      component.onNumberChange('calibrate_count', 60);
      component.onNumberChange('calibrate_count', 70);
      const [first, second] = httpMock.match(PUT);
      answerPut(first);
      expect(component.settings().calibrate_count).toBe(70);
      answerPut(second);
      expect(component.settings().calibrate_count).toBe(70);
    });

    it('turns the achievements box back on when the user keeps them', async () => {
      await flushInit({ enable_achievements: true });
      // The user answers once the question is on screen, not in the same tick.
      let answer!: (ok: boolean) => void;
      vi.spyOn(component['dialog'], 'confirmDestructive').mockReturnValue(
        new Promise<boolean>((resolve) => (answer = resolve)),
      );
      const box = [...(fixture.nativeElement as HTMLElement).querySelectorAll('.checkbox-row')]
        .find((row) => row.textContent?.includes('Enable achievements'))
        ?.querySelector('input[type="checkbox"]') as HTMLInputElement;
      expect(box.checked).toBe(true);
      box.click();
      await settleZoneless(fixture);
      expect(box.checked).toBe(false);
      answer(false);
      await settleZoneless(fixture);
      expect(box.checked).toBe(true);
      expect(component.settings().enable_achievements).toBe(true);
      httpMock.expectNone(PUT);
    });
  });
});
