import { ChangeDetectionStrategy, Component, computed, effect, input, output, signal, untracked } from '@angular/core';

import { FormsModule } from '@angular/forms';
import { map } from 'rxjs/operators';

import { ImporterField } from '../../models/api.models';
import { FieldListingFetcher, startFolderFor } from '../../utils/plugin-field-listing';
import {
  FolderBrowserBrowseFn,
  FolderBrowserComponent,
  FolderBrowserFileEntry,
} from '../folder-browser/folder-browser.component';

/** A ``plugin_path`` field: a path box whose *Browse* panel lists a tree the
 *  plugin serves (a remote API's folders, a bucket's prefixes), one folder at
 *  a time, through the plugin's ``get_field_listing``.
 *
 *  The ``vt-file-browser`` of a ``server_path`` field, with the server's
 *  ``/api/browse`` swapped for the host's {@link fetchListing}. The field's
 *  ``pick`` decides what the user picks: a file (double-click, or Enter on
 *  one), or with ``pick: 'folder'`` the folder the browser is showing, via
 *  its *Use this folder* button. The root cannot be picked, since an empty
 *  value is a field left blank.
 *
 *  When a field the plugin lists in ``depends_on`` changes, the panel closes,
 *  so the next *Browse* opens a tree listed for the new values. Blanking the
 *  stale value is the host's, in the same pass that refreshes dependent
 *  option lists (`DynamicFieldOptions.refreshDependentsOf`). */
@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-plugin-path-field',
  standalone: true,
  imports: [FormsModule, FolderBrowserComponent],
  templateUrl: './plugin-path-field.component.html',
  styleUrl: './plugin-path-field.component.scss',
})
export class PluginPathFieldComponent {
  /** The ``plugin_path`` field this widget edits. */
  readonly field = input.required<ImporterField>();

  /** Lists one folder of the field's tree, from whichever plugin family
   *  backs the form. */
  readonly fetchListing = input.required<FieldListingFetcher>();

  /** The form's current values: sent with every listing request, and read
   *  for the field's ``depends_on`` keys. */
  readonly values = input<Readonly<Record<string, unknown>>>({});

  /** The field's current value (a path). */
  readonly value = input('');

  /** DOM id of the path box, so a host's `<label for="…">` names it. */
  readonly inputId = input('');

  /** Emits the path the user typed or picked. */
  readonly pathSelected = output<string>();

  /** Enter in the path box, for a host whose form runs on Enter. */
  readonly entered = output<void>();

  readonly open = signal(false);
  readonly inputValue = signal('');
  /** The folder the open browser is showing, relative to the root. */
  readonly currentFolder = signal('');
  readonly picksFolder = computed(() => this.field().pick === 'folder');

  /** Where the browser opens: computed when *Browse* is pressed, and read
   *  once by the browser as it appears. */
  startPath = '';

  /** Bound to the inner ``<vt-folder-browser>``. An arrow function so
   *  ``this`` resolves when the child calls it. */
  readonly browseFn: FolderBrowserBrowseFn = (path: string) =>
    this.fetchListing()(this.field().key, path, { ...this.values() }).pipe(
      map((res) => ({
        directories: res.directories,
        files: res.files.map((f) => ({ ...f, size_bytes: f.size_bytes ?? undefined })),
        currentPath: res.current_path,
      })),
    );

  /** The values of the fields this one ``depends_on``, as one comparable key. */
  private readonly dependencyKey = computed(() => {
    const values = this.values();
    return (this.field().depends_on ?? []).map((key) => String(values[key] ?? '')).join('\u0000');
  });

  constructor() {
    // Mirror the host's value into the editable box; the user's keystrokes
    // change `inputValue` without touching `value`, so they never reset it.
    effect(() => {
      const value = this.value();
      untracked(() => this.inputValue.set(value));
    });
    let previous: string | undefined;
    effect(() => {
      const key = this.dependencyKey();
      if (previous !== undefined && key !== previous) {
        untracked(() => this.open.set(false));
      }
      previous = key;
    });
  }

  toggle(): void {
    if (this.open()) {
      this.open.set(false);
      return;
    }
    this.startPath = startFolderFor(this.inputValue(), this.field().pick);
    this.currentFolder.set('');
    this.open.set(true);
  }

  onInput(value: string): void {
    this.inputValue.set(value);
    this.pathSelected.emit(value);
  }

  onFileConfirmed(entry: FolderBrowserFileEntry): void {
    // A folder-picking field lists files only so the user can see what a
    // folder holds; picking one would submit a value of the wrong kind.
    if (this.picksFolder()) return;
    this.pick(entry.path);
  }

  useCurrentFolder(): void {
    const folder = this.currentFolder();
    if (folder) this.pick(folder);
  }

  private pick(path: string): void {
    this.inputValue.set(path);
    this.pathSelected.emit(path);
    this.open.set(false);
  }
}
