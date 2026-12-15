import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Observable, of, throwError } from 'rxjs';

import { ImporterField, PluginFieldListingResponse } from '../../models/api.models';
import { settleZoneless } from '../../testing/settle-resource';
import { configureZoneless } from '../../testing/zoneless-testbed';
import { startFolderFor } from '../../utils/plugin-field-listing';
import { PluginPathFieldComponent } from './plugin-path-field.component';

/** One listing request the browser made. */
interface ListingRequest {
  key: string;
  path: string;
  values: Readonly<Record<string, unknown>>;
}

/** A tiny plugin-served tree: two collections, one holding a file. */
const TREE: Record<string, PluginFieldListingResponse> = {
  '': {
    directories: [
      { name: 'Birds', path: 'birds' },
      { name: 'Cars', path: 'cars' },
    ],
    files: [{ name: 'readme.txt', path: 'readme.txt', size_bytes: null }],
    current_path: '',
  },
  birds: {
    directories: [],
    files: [{ name: 'Robins', path: 'birds/robins', size_bytes: 2048 }],
    current_path: 'birds',
  },
};

describe('PluginPathFieldComponent', () => {
  let fixture: ComponentFixture<PluginPathFieldComponent>;
  let requests: ListingRequest[];
  let picked: string[];

  const fetchListing = (
    key: string,
    path: string,
    values: Readonly<Record<string, unknown>>,
  ): Observable<PluginFieldListingResponse> => {
    requests.push({ key, path, values });
    const listing = TREE[path];
    return listing ? of(listing) : throwError(() => ({ error: { message: `No folder ${path}` } }));
  };

  function field(overrides: Partial<ImporterField> = {}): ImporterField {
    return { key: 'dataset', label: 'Dataset', field_type: 'plugin_path', required: true, ...overrides };
  }

  async function render(overrides: Partial<ImporterField> = {}, inputs: Record<string, unknown> = {}): Promise<void> {
    fixture.componentRef.setInput('field', field(overrides));
    fixture.componentRef.setInput('fetchListing', fetchListing);
    for (const [name, value] of Object.entries(inputs)) {
      fixture.componentRef.setInput(name, value);
    }
    await settleZoneless(fixture);
  }

  const el = (): HTMLElement => fixture.nativeElement as HTMLElement;
  const browseButton = (): HTMLButtonElement =>
    Array.from(el().querySelectorAll('button')).find((b) => /Browse|Hide/.test(b.textContent ?? '')) as HTMLButtonElement;
  const useFolderButton = (): HTMLButtonElement | undefined =>
    Array.from(el().querySelectorAll('button')).find((b) => b.textContent?.includes('Use this folder'));
  const rowNames = (): string[] =>
    Array.from(el().querySelectorAll('.vfb-row:not(.vfb-row--up) .vfb-name')).map((n) => n.textContent?.trim() ?? '');

  async function openBrowser(): Promise<void> {
    browseButton().click();
    await settleZoneless(fixture);
  }

  async function dblclickRow(name: string): Promise<void> {
    const row = Array.from(el().querySelectorAll('.vfb-row')).find((r) =>
      r.querySelector('.vfb-name')?.textContent?.trim() === name,
    );
    if (!row) throw new Error(`no row ${name}`);
    row.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    await settleZoneless(fixture);
  }

  beforeEach(async () => {
    await configureZoneless({ imports: [PluginPathFieldComponent] }).compileComponents();
    requests = [];
    picked = [];
    fixture = TestBed.createComponent(PluginPathFieldComponent);
    fixture.componentInstance.pathSelected.subscribe((p) => picked.push(p));
  });

  it('lists the root through the host fetcher, with the field key and form values', async () => {
    await render({}, { values: { api_key: 'k' } });
    expect(el().querySelector('vt-folder-browser')).toBeNull();

    await openBrowser();

    expect(requests).toEqual([{ key: 'dataset', path: '', values: { api_key: 'k' } }]);
    expect(rowNames()).toEqual(['Birds', 'Cars', 'readme.txt']);
  });

  it('picks a file on double-click, writes it into the box, and closes', async () => {
    await render();
    await openBrowser();
    await dblclickRow('Birds');
    expect(requests.map((r) => r.path)).toEqual(['', 'birds']);

    await dblclickRow('Robins');

    expect(picked).toEqual(['birds/robins']);
    expect((el().querySelector('input') as HTMLInputElement).value).toBe('birds/robins');
    expect(el().querySelector('vt-folder-browser')).toBeNull();
  });

  it('emits what the user types', async () => {
    await render();
    const input = el().querySelector('input') as HTMLInputElement;
    input.value = 'cars/vans';
    input.dispatchEvent(new Event('input'));
    await settleZoneless(fixture);

    expect(picked).toEqual(['cars/vans']);
  });

  it('picks the open folder in folder mode, never the root, and ignores files', async () => {
    await render({ pick: 'folder' });
    await openBrowser();

    expect(useFolderButton()?.disabled).toBe(true);
    await dblclickRow('readme.txt');
    expect(picked).toEqual([]);

    await dblclickRow('Birds');
    expect(useFolderButton()?.disabled).toBe(false);
    useFolderButton()!.click();
    await settleZoneless(fixture);

    expect(picked).toEqual(['birds']);
    expect(el().querySelector('vt-folder-browser')).toBeNull();
  });

  it('opens on the folder holding the current value', async () => {
    await render({}, { value: 'birds/robins' });
    await openBrowser();

    // The browser lists the root first to place the start path, then descends.
    expect(requests.map((r) => r.path)).toEqual(['', 'birds']);
    expect(rowNames()).toEqual(['Robins']);
  });

  it('shows the plugin error inline', async () => {
    await render({ pick: 'folder' }, { value: 'gone' });
    await openBrowser();
    // A start folder that cannot be listed falls back to the root.
    expect(rowNames()).toEqual(['Birds', 'Cars', 'readme.txt']);
    await dblclickRow('Cars');

    expect(el().querySelector('.vfb-error')?.textContent).toContain('No folder cars');
  });

  it('closes the browser when a field it depends on changes', async () => {
    await render({ depends_on: ['collection'] }, { values: { collection: 'a', other: '1' } });
    await openBrowser();

    fixture.componentRef.setInput('values', { collection: 'a', other: '2' });
    await settleZoneless(fixture);
    expect(el().querySelector('vt-folder-browser')).not.toBeNull();

    fixture.componentRef.setInput('values', { collection: 'b', other: '2' });
    await settleZoneless(fixture);
    expect(el().querySelector('vt-folder-browser')).toBeNull();
  });
});

describe('startFolderFor', () => {
  it('opens a file field on the value\'s parent folder', () => {
    expect(startFolderFor('birds/robins', 'file')).toBe('birds');
    expect(startFolderFor('readme.txt', 'file')).toBe('');
    expect(startFolderFor('', undefined)).toBe('');
  });

  it('opens a folder field on the value itself, without stray slashes', () => {
    expect(startFolderFor('/birds/', 'folder')).toBe('birds');
    expect(startFolderFor(' a/b ', 'folder')).toBe('a/b');
  });
});
