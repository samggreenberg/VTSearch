import { ComponentFixture, TestBed } from '@angular/core/testing';
import { By } from '@angular/platform-browser';
import { Observable, of, Subject, throwError } from 'rxjs';

import {
  AutoFindExporterChange,
  AutoFindSettingsComponent,
} from './auto-find-settings.component';
import { ExportersApiService } from '../../../../services/exporters-api.service';
import type { ExporterEntry } from '../../../../generated/api-client/models/exporter-entry';
import { ImporterField } from '../../../../models/api.models';
import { PluginFieldsFormComponent } from '../../../plugin-fields-form/plugin-fields-form.component';
import { provideZoneless } from '../../../../testing/zoneless-testbed';
import { settleZoneless } from '../../../../testing/settle-resource';

/**
 * Unit spec for the AutoFind settings sub-panel. The panel loads the pickable
 * exporters (a tab strip whose active tab is the auto-export target), keeping
 * per-exporter field values that it emits to the parent. (Which detectors
 * auto-run is chosen on the Dashboard's Drafts/AutoFind tabs, not here.) The
 * exporters API service is stubbed so the init subscription resolves
 * synchronously.
 */
describe('AutoFindSettingsComponent', () => {
  let fixture: ComponentFixture<AutoFindSettingsComponent>;
  let component: AutoFindSettingsComponent;

  const exporters = [
    {
      name: 'server_json_file',
      display_name: 'JSON File',
      description: 'Write results to a JSON file',
      icon: 'download',
      hidden_from_picker: false,
      supported_payloads: ['find_results', 'labelset'],
      ui_mode: 'form',
      fields: [
        { key: 'filepath', field_type: 'text', label: 'File path', default: '/out.json' },
        { key: 'mode', field_type: 'select', label: 'Mode', options: ['a', 'b'] },
      ] as ImporterField[],
    },
    {
      name: 'email',
      display_name: 'Email',
      description: 'Email the results',
      icon: 'mail',
      hidden_from_picker: false,
      supported_payloads: ['find_results', 'labelset'],
      ui_mode: 'form',
      fields: [] as ImporterField[],
    },
    {
      name: 'secret_internal',
      display_name: 'Internal',
      description: 'hidden',
      icon: '',
      hidden_from_picker: true,
      supported_payloads: ['find_results'],
      ui_mode: 'form',
      fields: [] as ImporterField[],
    },
  ] as unknown as ExporterEntry[];

  /** An exporter whose destination list is only knowable at runtime: the
   *  shape issue #3360 reported as broken on this panel. */
  const dynamicExporter = {
    name: 'remote_queue',
    display_name: 'Remote Queue',
    description: 'Post results to a queue',
    icon: '',
    hidden_from_picker: false,
    supported_payloads: ['find_results'],
    ui_mode: 'form',
    fields: [
      { key: 'account', field_type: 'select', label: 'Account', options: ['personal', 'team'], default: 'personal' },
      {
        key: 'queue',
        field_type: 'select',
        label: 'Queue',
        required: true,
        dynamic_options: true,
        depends_on: ['account'],
      },
    ] as ImporterField[],
  } as unknown as ExporterEntry;

  let exportersResponse: () => Observable<unknown>;
  /** Every `(field, values)` pair the panel asked options for, in order. */
  let optionsCalls: { exporter: string; field: string; values: Record<string, string> }[];
  let optionsResponse: (
    exporter: string,
    field: string,
    values: Record<string, string>,
  ) => Observable<{ options: { value: string; label: string }[] }>;

  beforeEach(() => {
    exportersResponse = () => of(exporters);
    optionsCalls = [];
    optionsResponse = (_exporter, _field, values) =>
      of({
        options: [
          { value: `${values['account']}-a`, label: `${values['account']} A` },
          { value: `${values['account']}-b`, label: `${values['account']} B` },
        ],
      });

    const exportersStub: Partial<ExportersApiService> = {
      getExporters: () => exportersResponse() as Observable<never>,
      getFieldOptions: (exporter: string, field: string, values: Record<string, string>) => {
        optionsCalls.push({ exporter, field, values });
        return optionsResponse(exporter, field, values) as Observable<never>;
      },
    };

    TestBed.configureTestingModule({
      imports: [AutoFindSettingsComponent],
      providers: [
        ...provideZoneless(),
        { provide: ExportersApiService, useValue: exportersStub },
      ],
    });
  });

  async function create(inputs: {
    exporter?: string;
    fieldValues?: Record<string, Record<string, string>>;
  } = {}): Promise<void> {
    fixture = TestBed.createComponent(AutoFindSettingsComponent);
    component = fixture.componentInstance;
    fixture.componentRef.setInput('autofindExporter', inputs.exporter ?? '');
    fixture.componentRef.setInput('autofindExporterFieldValues', inputs.fieldValues ?? {});
    await settleZoneless(fixture);
  }

  /** The active exporter's shared fields form. */
  function fieldsForm(): PluginFieldsFormComponent {
    return fixture.debugElement.query(By.directive(PluginFieldsFormComponent)).componentInstance;
  }

  /** Click the exporter tab labelled *label*, as a user does: the bound event
   *  is what schedules change detection under zoneless. */
  function clickTab(label: string): void {
    const tabs = Array.from((fixture.nativeElement as HTMLElement).querySelectorAll('.view-tab')) as HTMLButtonElement[];
    tabs.find((t) => t.textContent?.trim() === label)!.click();
  }

  function captureEmits(): AutoFindExporterChange[] {
    const out: AutoFindExporterChange[] = [];
    component.exporterChange.subscribe((v) => out.push(v));
    return out;
  }

  it('loads exporters, filtering out picker-hidden ones', async () => {
    await create();
    expect(component).toBeTruthy();
    expect(component.loadingExporters()).toBe(false);
    expect(component.exporters().map((e) => e.name)).toEqual(['server_json_file', 'email']);
  });

  it('points at the Dashboard AutoFind tab instead of hosting a detector checklist', async () => {
    await create();
    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('AutoFind');
    expect(text).not.toContain('Loading detectors…');
  });

  it('clears the "Loading…" placeholder in the DOM once the load settles (zoneless canary)', async () => {
    // Regression guard: the loading flag is written from an async subscribe
    // callback. As a plain property that write never schedules change
    // detection under zoneless, so the DOM stayed stuck on "Loading…" forever.
    // As a signal it repaints. settleZoneless() flushes only *scheduled* CD (it
    // does not force detectChanges), so a stale DOM here means a missing write.
    await create();
    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).not.toContain('Loading exporters…');
    // The real content rendered in place of the placeholder.
    expect(text).toContain('JSON File');
  });

  it('clears the exporter loading flag when the exporters call fails', async () => {
    exportersResponse = () => throwError(() => new Error('nope'));
    await create();
    expect(component.loadingExporters()).toBe(false);
    expect(component.exporters()).toEqual([]);
  });

  it('initialises the active exporter and cloned field values from inputs', async () => {
    const fv = { server_json_file: { filepath: '/saved.json' } };
    await create({ exporter: 'server_json_file', fieldValues: fv });
    expect(component.activeExporter).toBe('server_json_file');
    expect(component.fieldValue('filepath')).toBe('/saved.json');
    // Cloned, not aliased — editing the working copy must not touch the input.
    fieldsForm().setValue('filepath', '/edited.json');
    expect(component.fieldValue('filepath')).toBe('/edited.json');
    expect(fv.server_json_file.filepath).toBe('/saved.json');
  });

  it('reacts to input changes via the seeding effect', async () => {
    await create();
    expect(component.activeExporter).toBe('');

    fixture.componentRef.setInput('autofindExporter', 'server_json_file');
    fixture.componentRef.setInput('autofindExporterFieldValues', {
      server_json_file: { filepath: '/x.json', mode: 'b' },
    });
    await settleZoneless(fixture);

    expect(component.activeExporter).toBe('server_json_file');
    expect(component.fieldValues).toEqual({ server_json_file: { filepath: '/x.json', mode: 'b' } });
    expect((fixture.nativeElement.querySelector('#autofind-filepath') as HTMLInputElement).value).toBe('/x.json');
  });

  it('selectExporter seeds default field values on first pick and emits', async () => {
    await create();
    const emits = captureEmits();
    component.selectExporter('server_json_file');

    expect(component.activeExporter).toBe('server_json_file');
    // 'filepath' has a default; 'mode' is a strict select, which shows its
    // first option, so that is the value saved.
    expect(component.fieldValues['server_json_file']).toEqual({ filepath: '/out.json', mode: 'a' });
    expect(emits).toEqual([
      { exporter: 'server_json_file', fieldValues: { server_json_file: { filepath: '/out.json', mode: 'a' } } },
    ]);
  });

  describe('declared field defaults (issue #3874)', () => {
    it('seeds defaults into an exporter restored from saved settings', async () => {
      // The reporting case: the exporter was configured in an earlier session,
      // so the tab is already active and `selectExporter` — where seeding used
      // to live — is never called. The default was invisible in the UI.
      await create({ exporter: 'server_json_file', fieldValues: { server_json_file: {} } });
      expect(component.fieldValue('filepath')).toBe('/out.json');
    });

    it('seeds a field that gained a default after the exporter was configured', async () => {
      // The saved map exists and is non-empty, so a whole-map "is this
      // exporter new?" guard skips it forever; only a per-field check fills
      // the newly-defaulted key in.
      await create({
        exporter: 'server_json_file',
        fieldValues: { server_json_file: { mode: 'a' } },
      });
      expect(component.fieldValue('filepath')).toBe('/out.json');
      expect(component.fieldValue('mode')).toBe('a');
    });

    it('treats a saved empty string as blank, matching the backend', async () => {
      // A settings file written before the default existed carries `''`, which
      // `normalize_field_values` also reads as "the caller said nothing".
      await create({
        exporter: 'server_json_file',
        fieldValues: { server_json_file: { filepath: '   ' } },
      });
      expect(component.fieldValue('filepath')).toBe('/out.json');
    });

    it('never overwrites a value the user actually set', async () => {
      await create({
        exporter: 'server_json_file',
        fieldValues: { server_json_file: { filepath: '/mine.json' } },
      });
      expect(component.fieldValue('filepath')).toBe('/mine.json');
    });

    it('emits the seeded values so the parent persists what is on screen', async () => {
      // The other half of the report: saving without touching the field left
      // the default out of the settings file.
      const emits: AutoFindExporterChange[] = [];
      fixture = TestBed.createComponent(AutoFindSettingsComponent);
      component = fixture.componentInstance;
      component.exporterChange.subscribe((v) => emits.push(v));
      fixture.componentRef.setInput('autofindExporter', 'server_json_file');
      fixture.componentRef.setInput('autofindExporterFieldValues', {});
      await settleZoneless(fixture);

      expect(emits.at(-1)).toEqual({
        exporter: 'server_json_file',
        fieldValues: { server_json_file: { filepath: '/out.json', mode: 'a' } },
      });
    });

    it('does not emit when there is nothing to seed', async () => {
      // Opening the tab must not PUT the settings back unchanged — the parent
      // saves on every emit and flashes "Saved".
      await create({
        exporter: 'server_json_file',
        fieldValues: { server_json_file: { filepath: '/mine.json', mode: 'b' } },
      });
      const emits = captureEmits();
      fixture.componentRef.setInput('autofindExporterFieldValues', {
        server_json_file: { filepath: '/mine.json', mode: 'b' },
      });
      await settleZoneless(fixture);
      expect(emits).toEqual([]);
    });

    it('seeds once rather than re-emitting on the resulting input push-back', async () => {
      // The parent re-pushes both inputs after every emit, so a seed that
      // answered its own save would loop forever.
      const emits: AutoFindExporterChange[] = [];
      fixture = TestBed.createComponent(AutoFindSettingsComponent);
      component = fixture.componentInstance;
      component.exporterChange.subscribe((v) => emits.push(v));
      fixture.componentRef.setInput('autofindExporter', 'server_json_file');
      fixture.componentRef.setInput('autofindExporterFieldValues', {});
      await settleZoneless(fixture);

      // Play the parent back: it stores what we emitted and pushes it down.
      fixture.componentRef.setInput('autofindExporterFieldValues', emits.at(-1)!.fieldValues);
      await settleZoneless(fixture);

      expect(emits.length).toBe(1);
    });

    it('emits once per click when a pick both selects and seeds', async () => {
      await create();
      const emits = captureEmits();
      component.selectExporter('server_json_file');
      expect(emits.length).toBe(1);
    });
  });

  it('selectExporter to the None tab emits an empty exporter', async () => {
    await create({ exporter: 'server_json_file' });
    const emits = captureEmits();
    component.selectExporter('');
    expect(component.activeExporter).toBe('');
    expect(emits.at(-1)?.exporter).toBe('');
  });

  it('does not overwrite existing field values when re-selecting an exporter', async () => {
    await create({ exporter: 'server_json_file', fieldValues: { server_json_file: { filepath: '/keep.json' } } });
    component.selectExporter('server_json_file');
    expect(component.fieldValues['server_json_file']).toEqual({ filepath: '/keep.json', mode: 'a' });
  });

  it('activeFields returns the active exporter fields, or none for the None tab', async () => {
    await create({ exporter: 'server_json_file' });
    expect(component.activeFields.map((f) => f.key)).toEqual(['filepath', 'mode']);

    component.selectExporter('');
    expect(component.activeFields).toEqual([]);
  });

  it('saves an edit made in the form, and shows no form on the None tab', async () => {
    await create({ exporter: 'server_json_file' });
    const emits = captureEmits();

    const input = fixture.nativeElement.querySelector('#autofind-filepath') as HTMLInputElement;
    input.value = '/new.json';
    input.dispatchEvent(new Event('input'));
    expect(component.fieldValue('filepath')).toBe('/new.json');
    expect(emits.at(-1)).toEqual({
      exporter: 'server_json_file',
      fieldValues: { server_json_file: { filepath: '/new.json', mode: 'a' } },
    });

    clickTab('None');
    await settleZoneless(fixture);
    expect(fixture.debugElement.query(By.directive(PluginFieldsFormComponent))).toBeNull();
  });

  // An exporter's path names a file to write, which Browse (it picks only
  // files that exist) cannot name.
  it('gives a server path a plain box, not Browse', async () => {
    const server = {
      ...exporters[0],
      name: 'server_csv',
      fields: [{ key: 'filepath', field_type: 'server_path', default: 'data/hits.csv' }],
    } as unknown as ExporterEntry;
    exportersResponse = () => of([server]);
    await create({ exporter: 'server_csv' });
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('vt-file-browser')).toBeNull();
    expect((el.querySelector('#autofind-filepath') as HTMLInputElement).value).toBe('data/hits.csv');
  });

  describe('dynamic_options fields (issue #3360)', () => {
    beforeEach(() => {
      exportersResponse = () => of([...exporters, dynamicExporter]);
    });

    it('fetches the option list for the exporter restored from settings', async () => {
      await create({ exporter: 'remote_queue', fieldValues: { remote_queue: { account: 'team' } } });

      expect(optionsCalls).toEqual([
        { exporter: 'remote_queue', field: 'queue', values: { account: 'team' } },
      ]);
      expect(fieldsForm().fieldOptions.optionsFor(component.activeFields[1])).toEqual([
        { value: 'team-a', label: 'team A' },
        { value: 'team-b', label: 'team B' },
      ]);
    });

    it('renders the fetched options rather than the (empty) declared ones', async () => {
      await create({ exporter: 'remote_queue', fieldValues: { remote_queue: { account: 'team' } } });

      const options = Array.from(
        (fixture.nativeElement as HTMLElement).querySelectorAll('select.form-select option'),
      ).map((o) => o.textContent?.trim());
      expect(options).toContain('team A');
      expect(options).toContain('team B');
    });

    it('persists the auto-selected option so the parent saves a real value', async () => {
      await create({ exporter: 'remote_queue', fieldValues: { remote_queue: { account: 'team' } } });
      // `queue` is required with no default: the helper picks the first option,
      // which is only useful if the panel emits it onward.
      expect(component.fieldValue('queue')).toBe('team-a');
      expect(component.fieldValues['remote_queue']).toEqual({ account: 'team', queue: 'team-a' });
    });

    it('fetches options when the exporter tab is selected', async () => {
      await create();
      clickTab('Remote Queue');
      await settleZoneless(fixture);
      expect(optionsCalls).toEqual([
        { exporter: 'remote_queue', field: 'queue', values: { account: 'personal' } },
      ]);
    });

    it('re-fetches a dependent field when the field it depends on changes', async () => {
      await create({ exporter: 'remote_queue', fieldValues: { remote_queue: { account: 'personal' } } });
      optionsCalls = [];

      fieldsForm().setValue('account', 'team');
      fieldsForm().onFieldChanged('account');

      expect(optionsCalls).toEqual([
        { exporter: 'remote_queue', field: 'queue', values: { account: 'team', queue: '' } },
      ]);
      // The stale selection is replaced by one the new list actually offers.
      expect(component.fieldValue('queue')).toBe('team-a');
    });

    it('shows the fetch failure inline instead of an empty dropdown', async () => {
      // The 502 the options route returns when the plugin's remote service
      // fails, in the `flask_smorest.abort` envelope the app emits.
      optionsResponse = () =>
        throwError(() => ({ status: 502, error: { message: 'queue service down' } }));
      await create({ exporter: 'remote_queue' });

      expect(fieldsForm().fieldOptions.error()['queue']).toContain('queue service down');
      const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
      expect(text).toContain('queue service down');
    });

    it('drops the previous tab\'s options when switching exporters', async () => {
      await create({ exporter: 'remote_queue' });
      expect(fieldsForm().fieldOptions.options()['queue']).toBeTruthy();

      clickTab('JSON File');
      await settleZoneless(fixture);
      expect(fieldsForm().fieldOptions.options()['queue']).toBeUndefined();
    });

    it('never saves a list for the tab just left under the exporter just picked', async () => {
      const pending = new Subject<{ options: { value: string; label: string }[] }>();
      optionsResponse = () => pending;
      await create({ exporter: 'remote_queue' });
      const emits = captureEmits();

      // The list lands after the click but before the form takes the new
      // exporter's fields.
      clickTab('JSON File');
      pending.next({ options: [{ value: 'q-1', label: 'Q 1' }] });
      pending.complete();
      await settleZoneless(fixture);

      // Every save, not just the last: each one is a PUT of the settings.
      expect(emits.map((e) => e.fieldValues['server_json_file'])).toEqual([{ filepath: '/out.json', mode: 'a' }]);
      expect(component.fieldValues['server_json_file']).toEqual({ filepath: '/out.json', mode: 'a' });
    });
  });

  it('emits a cloned field-value map so the parent cannot mutate the working copy', async () => {
    await create({ exporter: 'server_json_file' });
    const emits = captureEmits();
    fieldsForm().setValue('filepath', '/x.json');
    const emitted = emits.at(-1)!.fieldValues;
    expect(emitted).not.toBe(component.fieldValues);
    expect(emitted['server_json_file']).not.toBe(component.fieldValues['server_json_file']);
  });
});
