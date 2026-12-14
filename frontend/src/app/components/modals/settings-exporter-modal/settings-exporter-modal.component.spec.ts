import { ComponentFixture, TestBed } from '@angular/core/testing';
import { By } from '@angular/platform-browser';

import { HttpTestingController } from '@angular/common/http/testing';
import { SettingsExporterModalComponent } from './settings-exporter-modal.component';
import { PluginFieldsFormComponent } from '../../plugin-fields-form/plugin-fields-form.component';
import { configureZoneless } from '../../../testing/zoneless-testbed';
import { settleResource, settleZoneless } from '../../../testing/settle-resource';
import { provideHttpTesting } from '../../../testing/test-providers';

describe('SettingsExporterModalComponent', () => {
  let component: SettingsExporterModalComponent;
  let fixture: ComponentFixture<SettingsExporterModalComponent>;
  let httpMock: HttpTestingController;

  // A fields-bearing exporter so selecting it does NOT immediately submit (the
  // field-less branch auto-submits); keeps the picker→form transition explicit.
  const mockExporters = [
    {
      name: 'server_json_file',
      display_name: 'JSON File',
      description: 'Export settings to JSON',
      fields: [{ key: 'filepath', field_type: 'text', label: 'File Path', required: true }],
    },
  ];

  beforeEach(async () => {
    await configureZoneless({
      imports: [SettingsExporterModalComponent],
      providers: [...provideHttpTesting()],
    }).compileComponents();

    fixture = TestBed.createComponent(SettingsExporterModalComponent);
    component = fixture.componentInstance;
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  // The exporter list rides an eager `rxResource` whose loader runs in a root
  // effect. `TestBed.tick()` runs that effect to issue the GET — `whenStable()`
  // can't be used here: a loading `rxResource` holds the app unstable, so it
  // would deadlock waiting for the flush. After flushing, `settleResource()`
  // commits the resolved value (microtask + tick) with no manual `detectChanges`.
  async function flushInit(): Promise<void> {
    TestBed.tick();
    httpMock.expectOne('/api/settings-exporters').flush(mockExporters);
    await settleResource();
  }

  /** `flushInit` with a caller-supplied exporter list, then a real click on the
   *  first picker card. The bound event is what schedules change detection under
   *  zoneless, so the form view actually renders, and seeds (fetching its
   *  ``dynamic_options`` lists), before the test looks. */
  async function openFirstExporter(exporters: unknown[]): Promise<void> {
    TestBed.tick();
    httpMock.expectOne('/api/settings-exporters').flush(exporters);
    await settleResource();
    (fixture.nativeElement.querySelector('.picker-card') as HTMLButtonElement).click();
    await settleZoneless(fixture);
  }

  /** The shared fields form the open exporter renders. */
  function fieldsForm(): PluginFieldsFormComponent {
    return fixture.debugElement.query(By.directive(PluginFieldsFormComponent)).componentInstance;
  }

  it('should create and render exporter cards', async () => {
    await flushInit();
    expect(component).toBeTruthy();
    expect(fixture.nativeElement.querySelectorAll('.picker-card').length).toBe(1);
  });

  // #4990: the action row used to sit inside the form <div>, where vt-modal's
  // `[modal-footer]` slot never sees it (projection only matches top-level
  // content), so the buttons scrolled with the body instead of staying pinned.
  it('projects the action buttons into the modal footer', async () => {
    await openFirstExporter(mockExporters);
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.modal-footer .form-actions .btn--primary')?.textContent).toContain('Export');
    expect(el.querySelector('.modal-body .form-actions')).toBeNull();
  });

  // #5816: Export used to be live with a required field empty.
  it('keeps Export disabled until every required field has a value, and says why', async () => {
    await openFirstExporter(mockExporters);
    const button = fixture.nativeElement.querySelector('.modal-footer .btn--primary') as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(button.title).toBe('File Path is required');

    fieldsForm().submitRequested.emit();
    httpMock.expectNone('/api/settings-exporters/export');

    fieldsForm().setValue('filepath', 'data/backup.json');
    await settleZoneless(fixture);
    expect(button.disabled).toBe(false);
    expect(button.title).toBe('Export settings to JSON File');

    fieldsForm().submitRequested.emit();
    const req = httpMock.expectOne('/api/settings-exporters/export');
    expect(req.request.body.field_values).toEqual({ filepath: 'data/backup.json' });
    req.flush({ message: 'ok' });
    component.close();
  });

  // An exporter's path names a file to write, which Browse (it picks only
  // files that exist) cannot name.
  it('gives a server path a plain box, not Browse', async () => {
    await openFirstExporter([
      { name: 'srv', fields: [{ key: 'filepath', field_type: 'server_path', default: 'data/settings_backup.json' }] },
    ]);
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('vt-file-browser')).toBeNull();
    expect((el.querySelector('#sef-filepath') as HTMLInputElement).value).toBe('data/settings_backup.json');
  });

  it('exports at once when there is nothing to ask, hidden fields still sent', async () => {
    await openFirstExporter([
      { name: 'download', fields: [{ key: 'format', field_type: 'text', default: 'json', hidden: true }] },
    ]);
    const req = httpMock.expectOne('/api/settings-exporters/export');
    expect(req.request.body).toEqual({ exporter_name: 'download', field_values: { format: 'json' } });
    req.flush({ message: 'done' });
    component.close();
  });

  // Zoneless staleness canary: the success message lands in an HTTP subscribe (an
  // unpatched callback) and repaints only because `successMessage` is a signal
  // read in the template. Drive a successful export and assert it renders with no
  // manual `detectChanges`.
  it('repaints the success message after a successful export (zoneless canary)', async () => {
    await openFirstExporter(mockExporters);
    fieldsForm().setValue('filepath', 'data/backup.json');

    component.submit();
    httpMock
      .expectOne('/api/settings-exporters/export')
      .flush({ message: 'Exported settings' });
    await settleZoneless(fixture);

    const ok = fixture.nativeElement.querySelector('.success-text') as HTMLElement;
    expect(ok).toBeTruthy();
    expect(ok.textContent).toContain('Exported settings');

    // Cancel the queued auto-close timer so it cannot leak past the test.
    component.close();
  });

  it('repaints the error text after a failed export (zoneless canary)', async () => {
    await openFirstExporter(mockExporters);
    fieldsForm().setValue('filepath', 'data/backup.json');

    component.submit();
    httpMock.expectOne('/api/settings-exporters/export').flush(
      { message: 'cannot write' },
      { status: 500, statusText: 'Server Error' },
    );
    await settleZoneless(fixture);

    const err = fixture.nativeElement.querySelector('.error-text') as HTMLElement;
    expect(err).toBeTruthy();
    expect(err.textContent).toContain('cannot write');
  });

  // Issue #3802 (export side): selecting an exporter must pre-fetch every
  // `dynamic_options` field so the plugin's `get_field_options()` runs.
  it('pre-fetches options for a dynamic_options field on exporter select', async () => {
    const dynamicExporter = {
      name: 'dyn',
      fields: [{ key: 'bucket', field_type: 'select', dynamic_options: true, required: true }],
    } as any;
    await openFirstExporter([dynamicExporter]);

    httpMock
      .expectOne((req) => req.url.endsWith('/api/settings-exporters/field-options/dyn'))
      .flush({ options: [{ value: 'b1', label: 'Bucket One' }] });
    await settleZoneless(fixture);

    expect(component.fieldsState().values['bucket']).toBe('b1');
    const options = fixture.nativeElement.querySelectorAll('select option');
    expect([...options].map((o: any) => o.textContent.trim())).toContain('Bucket One');
  });

  it('surfaces a field-options failure inline next to the field', async () => {
    const dynamicExporter = {
      name: 'dyn',
      fields: [{ key: 'bucket', field_type: 'select', dynamic_options: true }],
    } as any;
    await openFirstExporter([dynamicExporter]);
    httpMock
      .expectOne((req) => req.url.endsWith('/api/settings-exporters/field-options/dyn'))
      .flush({ message: 'bucket listing failed' }, { status: 502, statusText: 'Bad Gateway' });
    await settleZoneless(fixture);

    const err = fixture.nativeElement.querySelector('.error-text') as HTMLElement;
    expect(err).toBeTruthy();
    expect(err.textContent).toContain('bucket listing failed');
  });

  // #5661: an `rxResource`'s `value()` throws once its read fails, and the
  // exporter list read it straight through. So a failed list read threw from the
  // template, and the "Failed to load" message beside the list never rendered.
  it('shows "Failed to load settings exporters" when the list read fails', async () => {
    TestBed.tick();
    httpMock
      .expectOne('/api/settings-exporters')
      .flush({ message: 'boom' }, { status: 500, statusText: 'Internal Server Error' });
    await settleZoneless(fixture);

    expect(component.exporters()).toEqual([]);
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.error-text')?.textContent).toContain('Failed to load settings exporters');
    // An empty list says nothing about what exists when the read failed.
    expect(el.textContent).not.toContain('No settings exporters available');
    expect(el.querySelectorAll('.picker-card').length).toBe(0);
  });
});
