import { ComponentFixture, TestBed } from '@angular/core/testing';

import { HttpTestingController } from '@angular/common/http/testing';
import { GenericFormPickerComponent } from './generic-form-picker.component';
import { provideZoneless } from '../../../../../testing/zoneless-testbed';
import { provideHttpTesting } from '../../../../../testing/test-providers';
import { settleZoneless } from '../../../../../testing/settle-resource';

describe('GenericFormPickerComponent', () => {
  let component: GenericFormPickerComponent;
  let fixture: ComponentFixture<GenericFormPickerComponent>;
  let httpMock: HttpTestingController;

  const importer = {
    name: 'generic_form',
    display_name: 'Generic Form Importer',
    picker_view: 'form',
    supports_multi_output: true,
    available_converters_by_media_type: {},
    fields: [
      { key: 'media_type', field_type: 'select', label: 'Media Type', default: 'audio', options: ['audio', 'image'] },
      { key: 'path', field_type: 'text', label: 'Path', required: true },
    ],
  } as any;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [GenericFormPickerComponent],
      providers: [...provideZoneless(), ...provideHttpTesting()],
    }).compileComponents();

    fixture = TestBed.createComponent(GenericFormPickerComponent);
    component = fixture.componentInstance;
    fixture.componentRef.setInput('importers', [importer]);
    fixture.componentRef.setInput('mediaTypes', [
      { type_id: 'audio', name: 'Audio', folder_import_name: 'audio' } as any,
      { type_id: 'image', name: 'Image', folder_import_name: 'image' } as any,
    ]);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  function openAndFlush(): void {
    component.open(importer);
    httpMock.expectOne(req => req.url === '/api/embedders').flush({ embedders: [] });
    httpMock.expectOne(req => req.url === '/api/clippers').flush({ clippers: [] });
    httpMock.expectOne(req => req.url === '/api/cleaners').flush({ cleaners: [] });
  }

  it('pre-populates field defaults and requires the required field before submit', () => {
    openAndFlush();
    expect(component.formValues()['media_type']).toBe('audio');
    expect(component.canSubmit()).toBe(false);
    component.setFormValue('path', '/data/sounds');
    expect(component.canSubmit()).toBe(true);
  });

  it('names the first missing required field as the reason Import is disabled (#5533)', () => {
    openAndFlush();
    expect(component.submitBlocker()).toBe('Path is required');
    component.setFormValue('path', '/data/sounds');
    expect(component.submitBlocker()).toBe('');
  });

  it('asks for a ticked kind of media when Multi-Dataset has none (#5533)', () => {
    openAndFlush();
    component.setFormValue('path', '/data/sounds');
    component.setMultiDataset(true);
    component.onOutputDraftsChange(component.outputDrafts().map((d) => ({ ...d, checked: false })));
    expect(component.submitBlocker()).toBe('Tick at least one kind of media to import');
    expect(component.canSubmit()).toBe(false);
  });

  it('requires a visible_when field only while its condition holds (#5343)', () => {
    const conditional = {
      ...importer,
      fields: [
        importer.fields[0],
        { key: 'remote', field_type: 'checkbox', label: 'Remote', default: 'false' },
        { key: 'path', field_type: 'text', label: 'Path', required: true, visible_when: { remote: ['true'] } },
      ],
    };
    component.open(conditional);
    httpMock.expectOne(req => req.url === '/api/embedders').flush({ embedders: [] });
    httpMock.expectOne(req => req.url === '/api/clippers').flush({ clippers: [] });
    httpMock.expectOne(req => req.url === '/api/cleaners').flush({ cleaners: [] });

    expect(component.visibleImporterFields.map((f) => f.key)).not.toContain('path');
    expect(component.canSubmit()).toBe(true);

    component.setFormValue('remote', 'true');
    expect(component.visibleImporterFields.map((f) => f.key)).toContain('path');
    expect(component.canSubmit()).toBe(false);

    component.setFormValue('path', '/data/sounds');
    expect(component.canSubmit()).toBe(true);
  });

  it('submits via runImporter and reports success through importStarted', () => {
    openAndFlush();
    component.setFormValue('path', '/data/sounds');

    let started = false;
    component.importStarted.subscribe(() => (started = true));
    component.submit();

    const req = httpMock.expectOne('/api/dataset/import/generic_form');
    expect(req.request.body['path']).toBe('/data/sounds');
    req.flush({});

    expect(component.submitting()).toBe(false);
    expect(started).toBe(true);
  });

  it('coerces static string options into {value,label} pairs', () => {
    const staticSelect = { key: 's', field_type: 'select', options: ['x', 'y'] } as any;
    expect(component.fieldOptions.optionsFor(staticSelect)).toEqual([
      { value: 'x', label: 'x' },
      { value: 'y', label: 'y' },
    ]);
  });

  it('does not auto-select the first static option for a free-text combobox', () => {
    const freeTextImporter = {
      name: 'free_text_importer',
      fields: [{ key: 'q', field_type: 'select', options: ['a', 'b'], allow_free_text: true }],
    } as any;
    component.open(freeTextImporter);
    expect(component.formValues()['q']).toBeUndefined();
  });

  it('does not auto-select the first option for a required free-text combobox once options load', () => {
    const field = {
      key: 'q',
      field_type: 'select',
      dynamic_options: true,
      required: true,
      allow_free_text: true,
    } as any;
    component.open({ name: 'imp', fields: [field] } as any);
    httpMock
      .expectOne((req) => req.url.endsWith('/api/dataset/import/imp/options'))
      .flush({ options: [{ value: 'a', label: 'A' }] });
    expect(component.formValues()['q']).toBeUndefined();
  });

  // The two below type while the options request is still in flight: the
  // response has to judge the value typed since, not the one it was sent with.

  it('keeps a typed free-text value the refreshed options omit', () => {
    const field = { key: 'q', field_type: 'select', dynamic_options: true, allow_free_text: true } as any;
    component.open({ name: 'imp', fields: [field] } as any);
    component.setFormValue('q', 'hand-typed');
    httpMock
      .expectOne((req) => req.url.endsWith('/api/dataset/import/imp/options'))
      .flush({ options: [{ value: 'a', label: 'A' }] });
    expect(component.formValues()['q']).toBe('hand-typed');
  });

  it('clears a strict-select value the refreshed options omit', () => {
    const field = { key: 'q', field_type: 'select', dynamic_options: true } as any;
    component.open({ name: 'imp', fields: [field] } as any);
    component.setFormValue('q', 'stale');
    httpMock
      .expectOne((req) => req.url.endsWith('/api/dataset/import/imp/options'))
      .flush({ options: [{ value: 'a', label: 'A' }] });
    expect(component.formValues()['q']).toBe('');
  });

  it('blanks a dependent field when the field it depends on changes', () => {
    const fields = [
      { key: 'bucket', field_type: 'text' },
      { key: 'prefix', field_type: 'select', dynamic_options: true, depends_on: ['bucket'] },
    ] as any;
    component.open({ name: 'imp', fields } as any);
    httpMock
      .expectOne((req) => req.url.endsWith('/api/dataset/import/imp/options'))
      .flush({ options: [{ value: 'a/', label: 'a/' }] });
    component.setFormValue('prefix', 'a/');

    component.setFormValue('bucket', 'other');
    component.onFieldChanged('bucket');
    expect(component.formValues()['prefix']).toBe('');
    httpMock
      .expectOne((req) => req.url.endsWith('/api/dataset/import/imp/options'))
      .flush({ options: [{ value: 'b/', label: 'b/' }] });
  });

  it('browses a plugin_path field through the importer\'s listing route', async () => {
    const fields = [{ key: 'collection', field_type: 'plugin_path', label: 'Collection', pick: 'folder' }] as any;
    component.open({ name: 'imp', fields } as any);
    await settleZoneless(fixture);
    const el = fixture.nativeElement as HTMLElement;
    const browse = Array.from(el.querySelectorAll('vt-plugin-path-field button')).find(
      (b) => b.textContent?.trim() === 'Browse',
    ) as HTMLButtonElement;

    browse.click();
    await settleZoneless(fixture);
    const req = httpMock.expectOne((r) => r.url.endsWith('/api/dataset/import/imp/listing'));
    expect(req.request.body).toMatchObject({ field_key: 'collection', path: '' });
    req.flush({ directories: [{ name: 'Birds', path: 'birds' }], files: [], current_path: '' });
    await settleZoneless(fixture);

    expect(el.querySelector('.vfb-row--dir .vfb-name')?.textContent?.trim()).toBe('Birds');
  });

  describe('importer-suggested dataset name', () => {
    // The suggestion round trip is debounced, so every assertion here has to
    // step past SUGGESTED_NAME_DEBOUNCE_MS before the request exists.
    beforeEach(() => vi.useFakeTimers());
    afterEach(() => vi.useRealTimers());

    it('prefills the Dataset Name box with the name the importer would use', () => {
      openAndFlush();
      component.setFormValue('path', '/data/field-recordings');
      component.onFieldChanged('path');
      vi.advanceTimersByTime(300);

      const req = httpMock.expectOne('/api/dataset/import/generic_form/suggested-name');
      expect(req.request.body.values['path']).toBe('/data/field-recordings');
      // The importer is asked what it would pick, not handed the answer.
      expect(req.request.body.values['dataset_name']).toBeUndefined();
      req.flush({ dataset_name: 'Field Recordings' });

      expect(component.formValues()['dataset_name']).toBe('Field Recordings');
    });

    it('re-asks once a dynamic select resolves, so an opaque id can become a label', () => {
      const field = { key: 'query_id', field_type: 'select', dynamic_options: true, required: true } as any;
      component.open({ name: 'imp', fields: [field] } as any);
      httpMock
        .expectOne((req) => req.url.endsWith('/api/dataset/import/imp/options'))
        .flush({ options: [{ value: 'q-8f31', label: 'Q1 Field Survey' }] });
      expect(component.formValues()['query_id']).toBe('q-8f31');

      vi.advanceTimersByTime(300);
      const req = httpMock.expectOne('/api/dataset/import/imp/suggested-name');
      expect(req.request.body.values['query_id']).toBe('q-8f31');
      req.flush({ dataset_name: 'Q1 Field Survey' });

      expect(component.formValues()['dataset_name']).toBe('Q1 Field Survey');
    });

    it('stops asking once the user names the dataset themselves', () => {
      openAndFlush();
      component.onDatasetNameInput('My Corpus');
      component.setFormValue('path', '/data/sounds');
      component.onFieldChanged('path');
      vi.advanceTimersByTime(300);

      httpMock.expectNone((req) => req.url.endsWith('/suggested-name'));
      expect(component.formValues()['dataset_name']).toBe('My Corpus');
    });

    it('keeps the current name and stays silent when the importer errors', () => {
      openAndFlush();
      component.setFormValue('dataset_name', 'Earlier Suggestion');
      component.setFormValue('path', '/data/sounds');
      component.onFieldChanged('path');
      vi.advanceTimersByTime(300);

      httpMock
        .expectOne('/api/dataset/import/generic_form/suggested-name')
        .flush({ message: 'upstream down' }, { status: 502, statusText: 'Bad Gateway' });

      expect(component.formValues()['dataset_name']).toBe('Earlier Suggestion');
      expect(component.error()).toBe('');
    });

    it('keeps suggesting after a failed request', () => {
      openAndFlush();
      component.setFormValue('path', '/data/one');
      component.onFieldChanged('path');
      vi.advanceTimersByTime(300);
      httpMock
        .expectOne('/api/dataset/import/generic_form/suggested-name')
        .flush({ message: 'upstream down' }, { status: 502, statusText: 'Bad Gateway' });

      component.setFormValue('path', '/data/two');
      component.onFieldChanged('path');
      vi.advanceTimersByTime(300);
      httpMock.expectOne('/api/dataset/import/generic_form/suggested-name').flush({ dataset_name: 'Two' });

      expect(component.formValues()['dataset_name']).toBe('Two');
    });
  });

  // Zoneless oracle (docs/FRONTEND.md, *Testing*): no forced render, so a
  // write that notifies nothing shows up as stale DOM.

  it('paints the suggested name into the Dataset Name box (#5300)', async () => {
    const named = { ...importer, fields: [...importer.fields, { key: 'dataset_name', field_type: 'text', label: 'Dataset name' }] };
    component.open(named);
    httpMock.expectOne((req) => req.url === '/api/embedders').flush({ embedders: [] });
    httpMock.expectOne((req) => req.url === '/api/clippers').flush({ clippers: [] });
    httpMock.expectOne((req) => req.url === '/api/cleaners').flush({ cleaners: [] });
    await settleZoneless(fixture);
    const box = fixture.nativeElement.querySelector('#field-dataset_name') as HTMLInputElement;
    expect(box.value).toBe('');

    // The suggestion arrives from a debounced HTTP reply, outside any
    // template event.
    const req = await vi.waitFor(() => httpMock.expectOne('/api/dataset/import/generic_form/suggested-name'));
    req.flush({ dataset_name: 'Field Recordings' });
    await settleZoneless(fixture);
    expect(box.value).toBe('Field Recordings');
  });

  it('keeps the typed value in the box and the form', async () => {
    openAndFlush();
    await settleZoneless(fixture);
    const path = fixture.nativeElement.querySelector('#field-path') as HTMLInputElement;
    path.value = '/data/typed';
    path.dispatchEvent(new Event('input'));
    await settleZoneless(fixture);
    expect(component.formValues()['path']).toBe('/data/typed');
    expect(component.canSubmit()).toBe(true);
    expect(path.value).toBe('/data/typed');
    httpMock.match((r) => r.url.endsWith('/suggested-name')).forEach((r) => r.flush({ dataset_name: 's' }));
  });

  it('surfaces a server error without emitting importStarted', () => {
    openAndFlush();
    component.setFormValue('path', '/data/sounds');
    component.submit();

    httpMock.expectOne('/api/dataset/import/generic_form').flush(
      { message: 'boom' },
      { status: 500, statusText: 'Internal Server Error' },
    );

    expect(component.submitting()).toBe(false);
    expect(component.error()).toBe('boom');
  });

  describe('Multi-Dataset mode (#4703)', () => {
    function flushTypeOptions(mediaType: string): void {
      httpMock.expectOne((r) => r.url === '/api/embedders' && r.params.get('media_type') === mediaType).flush({ embedders: [] });
      httpMock.expectOne((r) => r.url === '/api/clippers' && r.params.get('media_type') === mediaType).flush({ clippers: [] });
      httpMock.expectOne((r) => r.url === '/api/cleaners' && r.params.get('media_type') === mediaType).flush({ cleaners: [] });
    }

    /** The suggested-name lookup is debounced on a real timer; drain it. */
    function drainSuggestedName(): void {
      httpMock.match((r) => r.url.endsWith('/suggested-name')).forEach((r) => r.flush({ dataset_name: 's' }));
    }

    it('is offered when the importer supports it and starts from the dropdown type', async () => {
      openAndFlush();
      expect(component.supportsMultiOutput).toBe(true);
      component.setMultiDataset(true);
      await settleZoneless(fixture);
      flushTypeOptions('audio');
      expect(component.outputDrafts().map((d) => [d.category, d.checked])).toEqual([
        ['audio', true],
        ['image', false],
      ]);
      // The editor is the picker's Advanced block's content (#5230): folded
      // away with it, and in place of the single dataset's fields once open,
      // the one Advanced block inside it being the ticked row's own.
      const advanced = component.importAdvanced()!;
      expect(advanced.multiDataset()).toBe(true);
      expect(fixture.nativeElement.querySelector('vt-multi-output-config')).toBeNull();
      advanced.toggleAdvanced();
      await settleZoneless(fixture);
      expect(fixture.nativeElement.querySelector('vt-import-advanced > vt-multi-output-config')).not.toBeNull();
      expect((fixture.nativeElement.querySelector('#import-advanced-multi') as HTMLInputElement).checked).toBe(true);
      expect(fixture.nativeElement.querySelectorAll('vt-multi-output-config vt-import-advanced').length).toBe(1);
      drainSuggestedName();
    });

    it('needs a ticked row before it can submit, then posts the outputs list', async () => {
      openAndFlush();
      component.setFormValue('path', '/data/mixed');
      component.setMultiDataset(true);
      await settleZoneless(fixture);
      flushTypeOptions('audio');
      expect(component.canSubmit()).toBe(true);

      component.onOutputDraftsChange(component.outputDrafts().map((d) => ({ ...d, checked: false })));
      expect(component.canSubmit()).toBe(false);
      component.onOutputDraftsChange(component.outputDrafts().map((d) => (d.category === 'image' ? { ...d, checked: true } : d)));
      await settleZoneless(fixture);
      flushTypeOptions('image');
      expect(component.canSubmit()).toBe(true);

      component.submit();
      const req = httpMock.expectOne('/api/dataset/import/generic_form');
      const body = req.request.body as Record<string, unknown>;
      expect(body['path']).toBe('/data/mixed');
      expect(body['media_type']).toBe('image');
      expect(body['outputs']).toEqual([
        { media_type: 'image', category: 'image', source_specs: [{ source_type: 'image', converter: null, params: {} }] },
      ]);
      expect(body['embedder']).toBeUndefined();
      req.flush({});
      drainSuggestedName();
    });
  });
});
