import { ComponentFixture, TestBed } from '@angular/core/testing';
import { HttpTestingController } from '@angular/common/http/testing';

import { AutoExportModalComponent } from './auto-export-modal.component';
import { configureZoneless } from '../../../testing/zoneless-testbed';
import { settleZoneless } from '../../../testing/settle-resource';
import { provideHttpTesting } from '../../../testing/test-providers';

/** The JSON source as `GET /api/labelset-sources` lists it. */
const jsonSource = {
  name: 'server_json_file',
  display_name: 'Server JSON File',
  description: '',
  icon: '',
  ui_mode: '',
  hidden_from_picker: false,
  supports_sync: true,
  supports_sharing: false,
  supports_recipient_search: false,
  fields: [
    { key: 'filepath', label: 'Save to (server path)', field_type: 'server_path', required: true },
    { key: 'note', label: 'Note', field_type: 'text', required: false },
  ],
};

describe('AutoExportModalComponent', () => {
  let fixture: ComponentFixture<AutoExportModalComponent>;
  let component: AutoExportModalComponent;
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await configureZoneless({
      imports: [AutoExportModalComponent],
      providers: [...provideHttpTesting()],
    }).compileComponents();
    fixture = TestBed.createComponent(AutoExportModalComponent);
    component = fixture.componentInstance;
    fixture.componentRef.setInput('detectorId', 'det1');
    fixture.componentRef.setInput('detectorName', 'Barks');
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  async function load(binding: object | null, sources: object[] = [jsonSource]): Promise<void> {
    await fixture.whenStable();
    httpMock.expectOne('/api/detectors/det1/labelset-source').flush(binding);
    httpMock.expectOne('/api/labelset-sources').flush(sources);
    await settleZoneless(fixture);
  }

  it('asks only for the fields the server did not fix, seeded with the detector’s own values', async () => {
    await load({
      source_name: 'server_json_file',
      display_name: 'Server JSON File',
      field_values: { note: 'mine' },
      inherited: false,
      fixed_keys: ['filepath'],
      missing_fields: [],
    });
    const inputs = fixture.nativeElement.querySelectorAll('vt-plugin-fields-form input');
    expect(inputs.length).toBe(1);
    expect((fixture.nativeElement.querySelector('#ae-note') as HTMLInputElement).value).toBe('mine');
    expect(component.fieldsState().values).toEqual({ note: 'mine' });
    expect(fixture.nativeElement.textContent).toContain('Server JSON File');
  });

  it('keeps Save disabled until every required field is filled, then PUTs the values', async () => {
    await load({
      source_name: 'server_json_file',
      display_name: 'Server JSON File',
      field_values: {},
      inherited: true,
      fixed_keys: [],
      missing_fields: ['filepath'],
    });
    const save = (): HTMLButtonElement => fixture.nativeElement.querySelector('.btn--primary');
    expect(save().disabled).toBe(true);
    expect(save().title).toBe('Save to (server path) is required');
    // A sync target's path names somewhere to write: a plain box, not Browse.
    const path = fixture.nativeElement.querySelector('#ae-filepath') as HTMLInputElement;
    expect(path.closest('vt-file-browser')).toBeNull();

    path.value = '/backups/barks.json';
    path.dispatchEvent(new Event('input'));
    await settleZoneless(fixture);
    expect(save().disabled).toBe(false);

    let saved = false;
    component.saved.subscribe(() => (saved = true));
    save().click();
    const req = httpMock.expectOne('/api/detectors/det1/labelset-source');
    expect(req.request.method).toBe('PUT');
    expect(req.request.body).toEqual({
      source_name: 'server_json_file',
      field_values: { filepath: '/backups/barks.json' },
    });
    req.flush({ ok: true, message: 'Labels will be auto-exported to Server JSON File.' });
    await settleZoneless(fixture);
    expect(saved).toBe(true);
  });

  it('shows the server’s refusal and stays open', async () => {
    await load({
      source_name: 'server_json_file',
      display_name: 'Server JSON File',
      field_values: { filepath: '../etc' },
      inherited: false,
      fixed_keys: [],
      missing_fields: [],
    });
    component.save();
    httpMock
      .expectOne('/api/detectors/det1/labelset-source')
      .flush({ message: 'Path escapes the allowed directory' }, { status: 400, statusText: 'Bad Request' });
    await settleZoneless(fixture);
    expect(fixture.nativeElement.querySelector('.error-text').textContent).toContain('Path escapes');
  });

  it('says so when the detector syncs nowhere', async () => {
    await load(null);
    expect(fixture.nativeElement.textContent).toContain('not auto-exported anywhere');
    expect(fixture.nativeElement.querySelector('.btn--primary')).toBeFalsy();
  });

  // #5840: the source's own routes fill in a dynamic select and back a
  // plugin_path field's browser, rather than the form falling back to the
  // declared options and a bare text box.
  it('fetches a dynamic select from the bound source and gives a plugin_path field its browser', async () => {
    const projectSource = {
      ...jsonSource,
      name: 'projects',
      display_name: 'Projects',
      fields: [
        { key: 'account', label: 'Account', field_type: 'text', required: true },
        {
          key: 'project',
          label: 'Project',
          field_type: 'select',
          required: true,
          dynamic_options: true,
          depends_on: ['account'],
        },
        { key: 'folder', label: 'Folder', field_type: 'plugin_path', required: false, pick: 'folder' },
      ],
    };
    await load(
      {
        source_name: 'projects',
        display_name: 'Projects',
        field_values: { account: 'birds' },
        inherited: false,
        fixed_keys: [],
        missing_fields: [],
      },
      [projectSource],
    );

    const req = httpMock.expectOne('/api/labelset-sources/field-options/projects');
    expect(req.request.method).toBe('POST');
    expect(req.request.body.field_key).toBe('project');
    expect(req.request.body.values.account).toBe('birds');
    req.flush({ options: [{ value: 'p-17', label: 'Robins' }] });
    await settleZoneless(fixture);

    const select = fixture.nativeElement.querySelector('#ae-project') as HTMLSelectElement;
    expect(Array.from(select.options).map((o) => o.textContent?.trim())).toContain('Robins');
    expect(fixture.nativeElement.querySelector('vt-plugin-path-field')).toBeTruthy();
  });
});
