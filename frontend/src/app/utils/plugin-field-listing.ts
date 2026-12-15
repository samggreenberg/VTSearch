import { Observable } from 'rxjs';

import type { PluginFieldListingResponse } from '../generated/api-client/models/plugin-field-listing-response';

/** Lists one folder of a ``plugin_path`` field's tree: the plugin's
 *  ``get_field_listing(field_key, path, current_values)``, reached through
 *  whichever plugin family's listing route backs the form. Supplied by the
 *  owning component, as {@link FieldOptionsFetcher} is for option lists, so
 *  the browser stays independent of which API serves it. */
export type FieldListingFetcher = (
  fieldKey: string,
  path: string,
  values: Readonly<Record<string, unknown>>,
) => Observable<PluginFieldListingResponse>;

/** The folder a ``plugin_path`` browser opens on for *value*: the value
 *  itself when the field picks a folder, its parent when it picks a file. */
export function startFolderFor(value: string, pick: string | undefined): string {
  const path = value.trim().replace(/^\/+|\/+$/g, '');
  if (pick === 'folder') return path;
  const slash = path.lastIndexOf('/');
  return slash < 0 ? '' : path.slice(0, slash);
}
