import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Observable, of, Subject } from 'rxjs';

import { FieldOptions, PluginFieldListingResponse } from '../../models/api.models';
import { settleZoneless } from '../../testing/settle-resource';
import { configureZoneless } from '../../testing/zoneless-testbed';
import {
  PluginFieldsFormComponent,
  PluginFieldsState,
  requiredFieldBlocker,
  seededFieldValues,
} from './plugin-fields-form.component';

/** One ``dynamic_options`` request the form made, answered by the test. */
interface OptionsRequest {
  key: string;
  values: Record<string, string>;
  reply: Subject<{ options: FieldOptions[] }>;
}

describe('PluginFieldsFormComponent', () => {
  let fixture: ComponentFixture<PluginFieldsFormComponent>;
  let component: PluginFieldsFormComponent;
  let requests: OptionsRequest[];
  /** Every ``plugin_path`` listing the form asked for, as ``key:path``. */
  let listings: string[];
  let states: PluginFieldsState[];
  let submits: number;

  const lastState = () => states[states.length - 1];

  /** Answer the newest pending request for *key*. */
  function answer(key: string, options: FieldOptions[]): void {
    const req = [...requests].reverse().find((r) => r.key === key);
    if (!req) throw new Error(`no options request for ${key}`);
    req.reply.next({ options });
    req.reply.complete();
  }

  function setFields(fields: unknown[]): void {
    fixture.componentRef.setInput('fields', fields);
    TestBed.tick(); // run the seeding effect under zoneless
  }

  beforeEach(async () => {
    await configureZoneless({ imports: [PluginFieldsFormComponent] }).compileComponents();
    requests = [];
    listings = [];
    states = [];
    submits = 0;

    fixture = TestBed.createComponent(PluginFieldsFormComponent);
    component = fixture.componentInstance;
    fixture.componentRef.setInput('idPrefix', 't-');
    fixture.componentRef.setInput(
      'fetchOptions',
      (key: string, values: Record<string, string>): Observable<{ options: FieldOptions[] }> => {
        const reply = new Subject<{ options: FieldOptions[] }>();
        requests.push({ key, values, reply });
        return reply;
      },
    );
    fixture.componentRef.setInput(
      'fetchListing',
      (key: string, path: string): Observable<PluginFieldListingResponse> => {
        listings.push(`${key}:${path}`);
        return of({ directories: [{ name: 'Birds', path: 'birds' }], files: [], current_path: path });
      },
    );
    component.stateChange.subscribe((s) => states.push(s));
    component.submitRequested.subscribe(() => submits++);
  });

  // --- Seeding ---

  it('seeds defaults and the first static select option, and reports them', () => {
    setFields([
      { key: 'mode', field_type: 'select', options: ['a', 'b'] },
      { key: 'path', field_type: 'text', default: '/tmp/x' },
      { key: 'free', field_type: 'text' },
    ]);

    expect(lastState()).toEqual({ values: { mode: 'a', path: '/tmp/x' }, file: null, fileFieldKey: null, blocker: '' });
  });

  it('does not auto-select the first static option for a free-text combobox', () => {
    expect(seededFieldValues([{ key: 'q', field_type: 'select', options: ['a', 'b'], allow_free_text: true }])).toEqual({});
  });

  it('seeds a hidden field, which is submitted but not rendered', async () => {
    setFields([
      { key: 'token', field_type: 'text', default: 'fixed', hidden: true },
      { key: 'name', field_type: 'text' },
    ]);
    await settleZoneless(fixture);

    expect(lastState().values).toEqual({ token: 'fixed' });
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('#t-token')).toBeNull();
    expect(el.querySelector('#t-name')).not.toBeNull();
  });

  it('re-seeds from scratch when the host binds another plugin\'s fields', () => {
    setFields([{ key: 'x', field_type: 'text' }]);
    component.setValue('x', 'typed');

    setFields([{ key: 'y', field_type: 'text', default: 'd' }]);

    expect(component.values()).toEqual({ y: 'd' });
    expect(lastState().values).toEqual({ y: 'd' });
  });

  // --- Dynamic options ---

  it('fetches dynamic options on seeding and auto-picks for a required strict select', () => {
    const field = { key: 'sheet', field_type: 'select', dynamic_options: true, required: true };
    setFields([field]);

    expect(requests.map((r) => r.key)).toEqual(['sheet']);
    // Nothing to pick yet, so the required field blocks.
    expect(lastState().blocker).toBe('sheet is required');

    answer('sheet', [{ value: 's1', label: 'Sheet 1' }]);

    expect(component.fieldOptions.optionsFor(field as never)).toEqual([{ value: 's1', label: 'Sheet 1' }]);
    // The auto-pick is reported like any other change.
    expect(lastState().values).toEqual({ sheet: 's1' });
    expect(lastState().blocker).toBe('');
  });

  it('does not auto-pick for a required free-text combobox once options load', () => {
    setFields([{ key: 'q', field_type: 'select', dynamic_options: true, required: true, allow_free_text: true }]);
    answer('q', [{ value: 'a', label: 'A' }]);
    expect(lastState().values['q']).toBeUndefined();
  });

  it('keeps a typed free-text value the refreshed options omit', () => {
    setFields([{ key: 'q', field_type: 'select', dynamic_options: true, allow_free_text: true }]);
    component.setValue('q', 'hand-typed');

    answer('q', [{ value: 'a', label: 'A' }]);

    expect(lastState().values['q']).toBe('hand-typed');
  });

  it('clears a strict-select value the refreshed options omit', () => {
    const field = { key: 'q', field_type: 'select', dynamic_options: true };
    setFields([field]);
    component.setValue('q', 'stale');

    answer('q', [{ value: 'a', label: 'A' }]);

    expect(lastState().values['q']).toBe('');
  });

  it('re-fetches a dependent field when its dependency changes, blanking it first', () => {
    const parent = { key: 'doc', field_type: 'select', dynamic_options: true };
    const child = { key: 'tab', field_type: 'select', dynamic_options: true, depends_on: ['doc'] };
    setFields([parent, child]);
    answer('doc', [{ value: 'doc-1', label: 'Doc 1' }]);
    answer('tab', [{ value: 't0', label: 'Tab 0' }]);
    component.setValue('tab', 't0');

    component.setValue('doc', 'doc-1');
    component.onFieldChanged('doc');

    expect(lastState().values['tab']).toBe('');
    const req = requests[requests.length - 1];
    expect(req.key).toBe('tab');
    expect(req.values['doc']).toBe('doc-1');
  });

  it('re-fetches a dependent when a plain text field it depends on is committed', async () => {
    setFields([
      { key: 'folder', field_type: 'text' },
      { key: 'file', field_type: 'select', dynamic_options: true, depends_on: ['folder'] },
    ]);
    answer('file', []);
    await settleZoneless(fixture);

    const input = (fixture.nativeElement as HTMLElement).querySelector('#t-folder') as HTMLInputElement;
    input.value = '/data';
    input.dispatchEvent(new Event('input'));
    // Each keystroke is reported, but only the commit re-fetches.
    expect(lastState().values['folder']).toBe('/data');
    expect(requests.length).toBe(1);

    input.dispatchEvent(new Event('change'));
    expect(requests.length).toBe(2);
    expect(requests[1].values).toEqual({ folder: '/data', file: '' });
  });

  it('drops an option list that lands after the host switched plugins', () => {
    setFields([{ key: 'path', field_type: 'select', dynamic_options: true, required: true }]);
    const stale = requests[0];

    setFields([{ key: 'path', field_type: 'select', dynamic_options: true, required: true }]);
    stale.reply.next({ options: [{ value: 'old', label: 'Old' }] });

    expect(lastState().values['path']).toBeUndefined();
  });

  it('reports nothing for an option list that lands after the form is gone', () => {
    setFields([{ key: 'q', field_type: 'select', dynamic_options: true, required: true }]);
    const count = states.length;
    fixture.destroy();

    answer('q', [{ value: 'a', label: 'A' }]);

    expect(states.length).toBe(count);
  });

  it('surfaces a dynamic-option fetch error inline', async () => {
    setFields([{ key: 'q', field_type: 'select', dynamic_options: true }]);
    requests[0].reply.error({ error: { message: 'boom' }, status: 502 });
    await settleZoneless(fixture);

    expect(component.fieldOptions.error()['q']).toBe('boom');
    expect((fixture.nativeElement as HTMLElement).querySelector('.error-text')?.textContent).toContain('boom');
  });

  it('coerces static string options into {value,label} pairs', () => {
    expect(component.fieldOptions.optionsFor({ key: 's', field_type: 'select', options: ['x', 'y'] } as never)).toEqual([
      { value: 'x', label: 'x' },
      { value: 'y', label: 'y' },
    ]);
  });

  // --- Required fields (#5793: every host now gets the same check) ---

  it('names the first unfilled required field as the blocker (#5533)', () => {
    setFields([
      { key: 'url', field_type: 'url', label: 'Media URL', required: true },
      { key: 'token', field_type: 'text', required: true },
    ]);
    expect(lastState().blocker).toBe('Media URL is required');
    component.setValue('url', 'https://example.com/a.wav');
    expect(lastState().blocker).toBe('token is required');
    component.setValue('token', '   ');
    expect(lastState().blocker).toBe('token is required');
    component.setValue('token', 'abc');
    expect(lastState().blocker).toBe('');
  });

  it('counts a number as a value, zero included', () => {
    const fields = [{ key: 'n', field_type: 'number', required: true }] as never[];
    expect(requiredFieldBlocker(fields, { n: 0 }, null)).toBe('');
    expect(requiredFieldBlocker(fields, { n: null }, null)).toBe('n is required');
  });

  it('requires a chosen file, not just a value, for a required file field', () => {
    const fields = [{ key: 'data', field_type: 'file', required: true }] as never[];
    expect(requiredFieldBlocker(fields, { data: 'labels.json' }, null)).toBe('data is required');
    expect(requiredFieldBlocker(fields, {}, new File(['{}'], 'labels.json'))).toBe('');
  });

  it('shows a visible_when field only while its checkbox is ticked, and only then requires it (#5343)', async () => {
    setFields([
      { key: 'enable_email', field_type: 'checkbox', default: 'false' },
      { key: 'email', field_type: 'email', required: true, visible_when: { enable_email: ['true'] } },
    ]);
    await settleZoneless(fixture);
    const el = fixture.nativeElement as HTMLElement;

    expect(el.querySelector('#t-email')).toBeNull();
    expect(lastState().blocker).toBe('');

    // A real click: the re-render must come from the event, not a manual tick.
    (el.querySelector('#t-enable_email') as HTMLInputElement).click();
    await settleZoneless(fixture);
    expect(el.querySelector('#t-email')).not.toBeNull();
    expect(lastState().blocker).toBe('email is required');
  });

  it('marks the control of a required field, not only its label (#4311)', async () => {
    setFields([
      { key: 'title', field_type: 'text', required: true },
      { key: 'note', field_type: 'text' },
      { key: 'kind', field_type: 'select', options: ['a', 'b'], required: true },
      { key: 'data', field_type: 'file', required: true },
      { key: 'path', field_type: 'server_path', required: true },
    ]);
    await settleZoneless(fixture);

    const el = fixture.nativeElement as HTMLElement;
    const control = (id: string) => el.querySelector(`#t-${id}`) as HTMLInputElement;
    expect(control('title').required).toBe(true);
    expect(control('note').required).toBe(false);
    expect(control('kind').required).toBe(true);
    expect(control('data').required).toBe(true);
    // The server-path browser forwards it to the path input it wraps.
    expect(control('path').required).toBe(true);

    // `.form-input:required:invalid` keys off the browser's own verdict: an
    // empty required field is missing its value, a defaulted one is not.
    expect(control('title').validity.valueMissing).toBe(true);
    expect(control('kind').validity.valueMissing).toBe(false);
  });

  // --- Widgets ---

  it('renders each field type with its own control', async () => {
    setFields([
      { key: 'a', field_type: 'text' },
      { key: 'b', field_type: 'password' },
      { key: 'c', field_type: 'email' },
      { key: 'd', field_type: 'url' },
      { key: 'e', field_type: 'number', min: '1', max: '9', step: '2' },
      { key: 'f', field_type: 'folder' },
      { key: 'g', field_type: 'select', options: ['x'] },
      { key: 'h', field_type: 'select', options: ['x'], allow_free_text: true },
      { key: 'i', field_type: 'checkbox' },
      { key: 'j', field_type: 'file', accept: '.json' },
      { key: 'k', field_type: 'server_path' },
    ]);
    await settleZoneless(fixture);
    const el = fixture.nativeElement as HTMLElement;
    const type = (id: string) => (el.querySelector(`#t-${id}`) as HTMLInputElement).type;

    expect(['a', 'b', 'c', 'd', 'e', 'f'].map(type)).toEqual(['text', 'password', 'email', 'url', 'number', 'text']);
    const num = el.querySelector('#t-e') as HTMLInputElement;
    expect([num.min, num.max, num.step]).toEqual(['1', '9', '2']);
    expect(el.querySelector('select#t-g')).not.toBeNull();
    expect(el.querySelector('vt-plugin-combobox')).not.toBeNull();
    expect(type('i')).toBe('checkbox');
    expect((el.querySelector('#t-j') as HTMLInputElement).accept).toBe('.json');
    // A server path is typed or browsed for; its label names the path box.
    const path = el.querySelector('#t-k') as HTMLInputElement;
    expect(path.closest('vt-file-browser')).not.toBeNull();
    expect(el.querySelector('label[for="t-k"]')).not.toBeNull();
    expect(path.getAttribute('aria-label')).toBeNull();
  });

  it('reports a server path as it is typed, and re-fetches what depends on it', async () => {
    setFields([
      { key: 'path', field_type: 'server_path' },
      { key: 'sheet', field_type: 'select', dynamic_options: true, depends_on: ['path'] },
    ]);
    answer('sheet', []);
    await settleZoneless(fixture);
    const input = (fixture.nativeElement as HTMLElement).querySelector('#t-path') as HTMLInputElement;

    input.value = '/data/labels.csv';
    input.dispatchEvent(new Event('input'));

    expect(lastState().values['path']).toBe('/data/labels.csv');
    expect(requests[requests.length - 1].values['path']).toBe('/data/labels.csv');
  });

  it('browses a plugin_path field through the host\'s listing fetcher', async () => {
    setFields([{ key: 'dataset', field_type: 'plugin_path', pick: 'folder' }]);
    await settleZoneless(fixture);
    const el = fixture.nativeElement as HTMLElement;
    const browse = Array.from(el.querySelectorAll('vt-plugin-path-field button')).find(
      (b) => b.textContent?.trim() === 'Browse',
    ) as HTMLButtonElement;

    browse.click();
    await settleZoneless(fixture);

    expect(listings).toEqual(['dataset:']);
    expect(el.querySelector('#t-dataset')).not.toBeNull();
    expect(el.querySelector('.vfb-row--dir .vfb-name')?.textContent?.trim()).toBe('Birds');
  });

  it('blanks a plugin_path field when a field it depends on is committed', () => {
    setFields([
      { key: 'bucket', field_type: 'text' },
      { key: 'key', field_type: 'plugin_path', depends_on: ['bucket'] },
    ]);
    component.setValue('key', 'photos/2024');
    component.setValue('bucket', 'other-bucket');

    component.onFieldChanged('bucket');

    expect(lastState().values).toEqual({ bucket: 'other-bucket', key: '' });
  });

  it('keeps a number field\'s value a number', async () => {
    setFields([{ key: 'n', field_type: 'number' }]);
    await settleZoneless(fixture);
    const input = (fixture.nativeElement as HTMLElement).querySelector('#t-n') as HTMLInputElement;
    input.value = '7';
    input.dispatchEvent(new Event('input'));
    expect(lastState().values['n']).toBe(7);
  });

  it('records a chosen file by name and hands the file to the host', () => {
    setFields([{ key: 'data', field_type: 'file', required: true }]);
    const file = new File(['{}'], 'labels.json');

    component.onFileSelected({ target: { files: [file] } } as never, 'data');

    expect(lastState()).toEqual({ values: { data: 'labels.json' }, file, fileFieldKey: 'data', blocker: '' });
  });

  it('asks the host to submit on Enter in a one-line field', async () => {
    setFields([{ key: 'url', field_type: 'url' }]);
    await settleZoneless(fixture);
    const input = (fixture.nativeElement as HTMLElement).querySelector('#t-url') as HTMLInputElement;
    const enter = new KeyboardEvent('keydown', { key: 'Enter', cancelable: true });

    input.dispatchEvent(enter);

    expect(submits).toBe(1);
    expect(enter.defaultPrevented).toBe(true);
  });

  it('asks the host to submit on Enter in a server path box', async () => {
    setFields([{ key: 'path', field_type: 'server_path' }]);
    await settleZoneless(fixture);
    const input = (fixture.nativeElement as HTMLElement).querySelector('#t-path') as HTMLInputElement;

    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));

    expect(submits).toBe(1);
  });

  it('shows the host\'s empty text when no field renders', async () => {
    fixture.componentRef.setInput('emptyText', 'Nothing to configure.');
    setFields([{ key: 'token', field_type: 'text', default: 'x', hidden: true }]);
    await settleZoneless(fixture);

    expect((fixture.nativeElement as HTMLElement).querySelector('.info-text')?.textContent).toContain(
      'Nothing to configure.',
    );
  });

  it('shows nothing in place of the fields when the host gives no empty text', async () => {
    setFields([]);
    await settleZoneless(fixture);
    expect((fixture.nativeElement as HTMLElement).textContent?.trim()).toBe('');
  });
});
