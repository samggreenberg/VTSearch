import { ComponentFixture, TestBed } from '@angular/core/testing';
import { By } from '@angular/platform-browser';

import { HttpTestingController } from '@angular/common/http/testing';
import { PluginImportFormComponent } from './plugin-import-form.component';
import { PluginFieldsFormComponent } from '../plugin-fields-form/plugin-fields-form.component';
import { provideZoneless } from '../../testing/zoneless-testbed';
import { settleZoneless } from '../../testing/settle-resource';
import { provideHttpTesting } from '../../testing/test-providers';
import { SeedImportersApiService } from '../../services/seed-importers-api.service';

/** The shared fields form a plugin-import form renders: the field mechanics
 *  themselves are pinned in its own spec; these tests drive it as a user
 *  would and check what the host does with what it reports. */
function fieldsForm(fixture: ComponentFixture<unknown>): PluginFieldsFormComponent {
  return fixture.debugElement.query(By.directive(PluginFieldsFormComponent)).componentInstance;
}

describe('PluginImportFormComponent (datasource-importer default binding)', () => {
  let component: PluginImportFormComponent;
  let fixture: ComponentFixture<PluginImportFormComponent>;
  let httpMock: HttpTestingController;

  function setImporter(importer: unknown): void {
    fixture.componentRef.setInput('importer', importer);
    TestBed.tick(); // run the reset effect under zoneless
  }

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [PluginImportFormComponent],
      providers: [...provideZoneless(), ...provideHttpTesting()],
    }).compileComponents();

    fixture = TestBed.createComponent(PluginImportFormComponent);
    component = fixture.componentInstance;
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('renders the importer\'s fields through the shared form', () => {
    setImporter({
      name: 'imp',
      fields: [
        { key: 'mode', field_type: 'select', options: ['a', 'b'] },
        { key: 'path', field_type: 'text', default: '/tmp/x' },
      ],
    });

    expect(fieldsForm(fixture).values()).toEqual({ mode: 'a', path: '/tmp/x' });
    expect(component.fieldsState().values).toEqual({ mode: 'a', path: '/tmp/x' });
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('#pif-mode')).not.toBeNull();
    expect(el.querySelector('#pif-path')).not.toBeNull();
  });

  it('fetches dynamic options from the datasource importers by default', () => {
    setImporter({ name: 'svc', fields: [{ key: 'sheet', field_type: 'select', dynamic_options: true, required: true }] });

    const req = httpMock.expectOne('/api/datasource-import/svc/options');
    expect(req.request.method).toBe('POST');
    expect(req.request.body.field_key).toBe('sheet');
    req.flush({ options: [{ value: 's1', label: 'Sheet 1' }] });

    expect(component.fieldsState().values['sheet']).toBe('s1');
  });

  it('blocks submit until every required field is filled, and says why (#5533)', async () => {
    setImporter({
      name: 'url_download',
      fields: [{ key: 'url', field_type: 'url', label: 'Media URL', required: true }],
    });
    await settleZoneless(fixture);
    const button = (fixture.nativeElement as HTMLElement).querySelector('.load-btn') as HTMLButtonElement;
    expect(component.canSubmit).toBe(false);
    expect(button.disabled).toBe(true);
    expect(button.title).toBe('Media URL is required');

    fieldsForm(fixture).setValue('url', 'https://example.com/a.wav');
    await settleZoneless(fixture);
    expect(component.canSubmit).toBe(true);
    expect(button.disabled).toBe(false);
    expect(button.title).toBe('Fetch this media item and use it as the example');
  });

  it('runs the importer on Enter in a field, once it can', () => {
    setImporter({ name: 'url_download', fields: [{ key: 'url', field_type: 'url', required: true }] });
    const form = fieldsForm(fixture);

    form.submitRequested.emit();
    httpMock.expectNone('/api/datasource-import/url_download');

    form.setValue('url', 'https://example.com/a.wav');
    form.submitRequested.emit();
    httpMock.expectOne('/api/datasource-import/url_download').flush({ filename: 'a.wav', original_name: 'a.wav' });
  });

  it('posts the values and emits the fetched item on success', () => {
    vi.spyOn(component.imported, 'emit');
    setImporter({
      name: 'url_download',
      fields: [{ key: 'url', field_type: 'url', required: true }],
    });
    fieldsForm(fixture).setValue('url', 'https://example.com/a.wav');

    component.submit();

    const req = httpMock.expectOne('/api/datasource-import/url_download');
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({ url: 'https://example.com/a.wav' });
    const origin = { importer: 'url_download', params: { url: 'https://example.com/a.wav' } };
    req.flush({ filename: 'abc.wav', original_name: 'a.wav', origin });

    // The durable origin passes through untouched (issue #2774).
    expect(component.imported.emit).toHaveBeenCalledWith({
      filename: 'abc.wav',
      original_name: 'a.wav',
      origin,
    });
    expect(component.submitting()).toBe(false);
  });

  it('sends multipart when the importer declares a file field', () => {
    setImporter({
      name: 'uploader',
      fields: [{ key: 'file', field_type: 'file', required: true }],
    });
    const file = new File([new Uint8Array([1, 2, 3])], 'clip.wav');
    fieldsForm(fixture).onFileSelected({ target: { files: [file] } } as never, 'file');

    component.submit();

    const req = httpMock.expectOne('/api/datasource-import/uploader');
    expect(req.request.body instanceof FormData).toBe(true);
    // FormData.append clones the File under jsdom, so compare by name.
    expect(((req.request.body as FormData).get('file') as File).name).toBe('clip.wav');
    req.flush({ filename: 'x.wav', original_name: 'clip.wav' });
  });

  it('surfaces a run failure without emitting', () => {
    vi.spyOn(component.imported, 'emit');
    setImporter({
      name: 'server_file',
      fields: [{ key: 'path', field_type: 'server_path', required: true }],
    });
    fieldsForm(fixture).setValue('path', '/nope.wav');

    component.submit();
    httpMock
      .expectOne('/api/datasource-import/server_file')
      .flush({ message: 'File not found: /nope.wav' }, { status: 400, statusText: 'Bad Request' });

    expect(component.error()).toBe('File not found: /nope.wav');
    expect(component.imported.emit).not.toHaveBeenCalled();
    expect(component.submitting()).toBe(false);
  });

  it('resets state when the parent selects a different importer', () => {
    setImporter({ name: 'a', fields: [{ key: 'x', field_type: 'text' }] });
    fieldsForm(fixture).setValue('x', 'typed');
    component.error.set('stale');

    setImporter({ name: 'b', fields: [{ key: 'y', field_type: 'text', default: 'd' }] });

    expect(component.fieldsState().values).toEqual({ y: 'd' });
    expect(component.error()).toBe('');
  });
});

describe('PluginImportFormComponent (rebound to another plugin family)', () => {
  let component: PluginImportFormComponent;
  let fixture: ComponentFixture<PluginImportFormComponent>;
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [PluginImportFormComponent],
      providers: [...provideZoneless(), ...provideHttpTesting()],
    }).compileComponents();

    fixture = TestBed.createComponent(PluginImportFormComponent);
    component = fixture.componentInstance;
    httpMock = TestBed.inject(HttpTestingController);
    // Seed importers: the batch, unlabeled sibling of datasource importers.
    fixture.componentRef.setInput('api', TestBed.inject(SeedImportersApiService));
    fixture.componentRef.setInput('importer', {
      name: 'holder',
      fields: [{ key: 'cluster', field_type: 'select', dynamic_options: true, required: true }],
    });
    TestBed.tick();
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('routes dynamic options to the bound family, not the datasource default', () => {
    const req = httpMock.expectOne('/api/seed-import/holder/options');
    expect(req.request.body.field_key).toBe('cluster');
    req.flush({ options: [{ value: 'c1', label: 'Cluster 1' }] });

    expect(component.fieldsState().values['cluster']).toBe('c1');
  });

  it('routes the run to the bound family and emits its batch response', () => {
    vi.spyOn(component.imported, 'emit');
    httpMock.expectOne('/api/seed-import/holder/options').flush({ options: [] });
    fieldsForm(fixture).setValue('cluster', 'c1');

    component.submit();

    const req = httpMock.expectOne('/api/seed-import/holder');
    expect(req.request.body).toEqual({ cluster: 'c1' });
    const batch = { items: [{ filename: 'a.wav', original_name: 'near.wav' }], count: 1, truncated: false };
    req.flush(batch);

    expect(component.imported.emit).toHaveBeenCalledWith(batch);
  });

  it('uses the caller-supplied submit label and error fallback', () => {
    fixture.componentRef.setInput('submitLabel', 'Add seeds');
    fixture.componentRef.setInput('errorFallback', 'Failed to fetch seeds');
    TestBed.tick();
    httpMock.expectOne('/api/seed-import/holder/options').flush({ options: [] });
    fieldsForm(fixture).setValue('cluster', 'c1');

    component.submit();
    httpMock.expectOne('/api/seed-import/holder').flush(null, { status: 500, statusText: 'Boom' });

    expect(component.submitLabel()).toBe('Add seeds');
    expect(component.error()).toBe('Failed to fetch seeds');
  });
});
