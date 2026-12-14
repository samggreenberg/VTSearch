import { ComponentFixture, TestBed } from '@angular/core/testing';
import { By } from '@angular/platform-browser';

import { HttpTestingController } from '@angular/common/http/testing';
import { SettingsImporterModalComponent } from './settings-importer-modal.component';
import { PluginFieldsFormComponent } from '../../plugin-fields-form/plugin-fields-form.component';
import { configureZoneless } from '../../../testing/zoneless-testbed';
import { settleResource, settleZoneless } from '../../../testing/settle-resource';
import { provideHttpTesting } from '../../../testing/test-providers';

describe('SettingsImporterModalComponent', () => {
  let component: SettingsImporterModalComponent;
  let fixture: ComponentFixture<SettingsImporterModalComponent>;
  let httpMock: HttpTestingController;

  const mockImporters = [
    {
      name: 'server_json_file',
      display_name: 'JSON File',
      description: 'Import settings from JSON',
      fields: [{ key: 'filepath', field_type: 'text', label: 'File Path', required: true }],
    },
  ];

  beforeEach(async () => {
    await configureZoneless({
      imports: [SettingsImporterModalComponent],
      providers: [...provideHttpTesting()],
    }).compileComponents();

    fixture = TestBed.createComponent(SettingsImporterModalComponent);
    component = fixture.componentInstance;
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  // The importer list rides an eager `rxResource` whose loader runs in a root
  // effect. `TestBed.tick()` runs that effect to issue the GET — `whenStable()`
  // can't be used here: a loading `rxResource` holds the app unstable, so it
  // would deadlock waiting for the flush. After flushing, `settleResource()`
  // commits the resolved value (microtask + tick) with no manual `detectChanges`.
  async function flushInit(): Promise<void> {
    TestBed.tick();
    httpMock.expectOne('/api/settings-importers').flush(mockImporters);
    await settleResource();
  }

  /** `flushInit` with a caller-supplied importer list, then a real click on the
   *  first picker card. Going through the bound event (rather than calling
   *  `selectImporter()` directly) is what schedules change detection under
   *  zoneless, so the form view actually renders, and seeds (fetching its
   *  ``dynamic_options`` lists), before the test looks. */
  async function openFirstImporter(importers: unknown[]): Promise<void> {
    TestBed.tick();
    httpMock.expectOne('/api/settings-importers').flush(importers);
    await settleResource();
    (fixture.nativeElement.querySelector('.picker-card') as HTMLButtonElement).click();
    await settleZoneless(fixture);
  }

  /** The shared fields form the open importer renders. */
  function fieldsForm(): PluginFieldsFormComponent {
    return fixture.debugElement.query(By.directive(PluginFieldsFormComponent)).componentInstance;
  }

  it('should create and render importer cards', async () => {
    await flushInit();
    expect(component).toBeTruthy();
    expect(fixture.nativeElement.querySelectorAll('.picker-card').length).toBe(1);
  });

  // #4990: the action row used to sit inside the form <div>, where vt-modal's
  // `[modal-footer]` slot never sees it (projection only matches top-level
  // content), so the buttons scrolled with the body instead of staying pinned.
  it('projects the action buttons into the modal footer', async () => {
    await openFirstImporter(mockImporters);
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.modal-footer .form-actions .btn--primary')?.textContent).toContain('Import');
    expect(el.querySelector('.modal-body .form-actions')).toBeNull();
  });

  // #5816: Import used to be live with a required field empty, so the import
  // failed only once it reached the server.
  it('keeps Import disabled until every required field has a value, and says why', async () => {
    await openFirstImporter(mockImporters);
    const button = fixture.nativeElement.querySelector('.modal-footer .btn--primary') as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(button.title).toBe('File Path is required');

    // Enter in a field can't get past it either.
    fieldsForm().submitRequested.emit();
    httpMock.expectNone('/api/settings-importers/import/server_json_file');

    fieldsForm().setValue('filepath', '/data/settings.json');
    await settleZoneless(fixture);
    expect(button.disabled).toBe(false);
    expect(button.title).toBe('Import settings from JSON File');

    fieldsForm().submitRequested.emit();
    const req = httpMock.expectOne('/api/settings-importers/import/server_json_file');
    expect(req.request.body).toEqual({ filepath: '/data/settings.json' });
    req.flush({ message: 'ok' });
    component.close();
  });

  // An importer reads a file that exists, so its server path can be browsed for.
  it('offers Browse for a server path', async () => {
    await openFirstImporter([{ name: 'srv', fields: [{ key: 'filepath', field_type: 'server_path' }] }]);
    expect((fixture.nativeElement as HTMLElement).querySelector('#sif-filepath')?.closest('vt-file-browser')).not.toBeNull();
  });

  it('says so when an importer takes no configuration', async () => {
    await openFirstImporter([{ name: 'bare', fields: [] }]);
    expect((fixture.nativeElement as HTMLElement).querySelector('.importer-form .info-text')?.textContent).toContain(
      'This importer requires no additional configuration.',
    );
  });

  // Zoneless staleness canary: the success message lands in an HTTP subscribe (an
  // unpatched callback) and repaints only because `successMessage` is a signal
  // read in the template. Drive a successful import and assert it renders with no
  // manual `detectChanges`.
  it('repaints the success message after a successful import (zoneless canary)', async () => {
    await openFirstImporter(mockImporters);
    fieldsForm().setValue('filepath', '/data/settings.json');

    component.submit();
    httpMock
      .expectOne('/api/settings-importers/import/server_json_file')
      .flush({ message: 'Imported 7 settings' });
    await settleZoneless(fixture);

    const ok = fixture.nativeElement.querySelector('.success-text') as HTMLElement;
    expect(ok).toBeTruthy();
    expect(ok.textContent).toContain('Imported 7 settings');

    // Cancel the queued auto-close timer so it cannot leak past the test.
    component.close();
  });

  it('repaints the error text after a failed import (zoneless canary)', async () => {
    await openFirstImporter(mockImporters);
    fieldsForm().setValue('filepath', '/data/settings.json');

    component.submit();
    httpMock.expectOne('/api/settings-importers/import/server_json_file').flush(
      { message: 'bad file' },
      { status: 400, statusText: 'Bad Request' },
    );
    await settleZoneless(fixture);

    const err = fixture.nativeElement.querySelector('.error-text') as HTMLElement;
    expect(err).toBeTruthy();
    expect(err.textContent).toContain('bad file');
  });

  // Issue #3802: selecting an importer must pre-fetch every `dynamic_options`
  // field, which is the round-trip that calls the plugin's
  // `get_field_options()`. Before the fix no request was ever issued.
  it('pre-fetches options for a dynamic_options field on importer select', async () => {
    const dynamicImporter = {
      name: 'dyn',
      fields: [{ key: 'profile', field_type: 'select', dynamic_options: true, required: true }],
    } as any;
    await openFirstImporter([dynamicImporter]);

    httpMock
      .expectOne((req) => req.url.endsWith('/api/settings-importers/field-options/dyn'))
      .flush({ options: [{ value: 'p1', label: 'Profile One' }] });
    await settleZoneless(fixture);

    expect(fieldsForm().fieldOptions.optionsFor(dynamicImporter.fields[0])).toEqual([
      { value: 'p1', label: 'Profile One' },
    ]);
    // A required strict select auto-selects the first fetched option.
    expect(component.fieldsState().values['profile']).toBe('p1');

    const options = fixture.nativeElement.querySelectorAll('select option');
    expect([...options].map((o: any) => o.textContent.trim())).toContain('Profile One');
  });

  it('sends the current form values so depends_on chains resolve', async () => {
    const dynamicImporter = {
      name: 'dyn',
      fields: [
        { key: 'kind', field_type: 'select', options: ['audio', 'image'] },
        { key: 'profile', field_type: 'select', dynamic_options: true, depends_on: ['kind'] },
      ],
    } as any;
    await openFirstImporter([dynamicImporter]);
    httpMock
      .expectOne((req) => req.url.endsWith('/api/settings-importers/field-options/dyn'))
      .flush({ options: [] });

    await settleZoneless(fixture);
    fieldsForm().setValue('kind', 'image');
    fieldsForm().onFieldChanged('kind');
    const req = httpMock.expectOne((r) => r.url.endsWith('/api/settings-importers/field-options/dyn'));
    expect(req.request.body).toEqual({ field_key: 'profile', values: { kind: 'image', profile: '' } });
    req.flush({ options: [] });
  });

  it('surfaces a field-options failure inline next to the field', async () => {
    const dynamicImporter = {
      name: 'dyn',
      fields: [{ key: 'profile', field_type: 'select', dynamic_options: true }],
    } as any;
    await openFirstImporter([dynamicImporter]);
    httpMock
      .expectOne((req) => req.url.endsWith('/api/settings-importers/field-options/dyn'))
      .flush({ message: 'remote listing failed' }, { status: 502, statusText: 'Bad Gateway' });
    await settleZoneless(fixture);

    const err = fixture.nativeElement.querySelector('.error-text') as HTMLElement;
    expect(err).toBeTruthy();
    expect(err.textContent).toContain('remote listing failed');
  });

  // #5661: an `rxResource`'s `value()` throws once its read fails, and the
  // importer list read it straight through. So a failed list read threw from the
  // template, and the "Failed to load" message beside the list never rendered.
  it('shows "Failed to load settings importers" when the list read fails', async () => {
    TestBed.tick();
    httpMock
      .expectOne('/api/settings-importers')
      .flush({ message: 'boom' }, { status: 500, statusText: 'Internal Server Error' });
    await settleZoneless(fixture);

    expect(component.importers()).toEqual([]);
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.error-text')?.textContent).toContain('Failed to load settings importers');
    // An empty list says nothing about what exists when the read failed.
    expect(el.textContent).not.toContain('No settings importers available');
    expect(el.querySelectorAll('.picker-card').length).toBe(0);
  });
});
