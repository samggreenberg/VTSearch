import {
  CleanerSelection,
  ConverterInfo,
  DetectMediaTypeResponse,
  ImporterInfo,
  MediaTypeInfo,
  SourceSpec,
} from '../../../../../models/api.models';
import { composeEmbedders } from './media-type.util';

/** Pure helpers behind the Add Dataset dialog's **Multi-Dataset** mode (#4703).
 *
 *  In multi mode the single "Dataset media type" dropdown gives way to one
 *  row per *ingestion category* - Image, Audio, Video, Text, Document, Face -
 *  and every ticked row becomes its own dataset of one import.  Each row is an
 *  {@link OutputDraft}: what the user has decided for that dataset (ticked or
 *  not, its conversion target, its source rows, embedders, clipper, cleanup).
 *  The picker components own the draft list; `<vt-multi-output-config>` edits
 *  it; {@link draftToOutputRequest} turns a ticked draft into one entry of the
 *  request's `outputs` list.
 *
 *  Three shapes of category, following the media types' `importable` /
 *  `embeddable` / `converts_to` flags (`docs/EXTENDING-media.md`):
 *
 *  - an **embeddable, importable** type (image, audio, video, text) is a
 *    dataset of its own files, plus whatever other source types the user
 *    pulls in through converters - the ordinary Include-media matrix;
 *  - a **convert-out** type (document) has no embedder, so its dataset is of
 *    the converted media (`document2image` pages by default, or extracted
 *    text), and its only source is the category itself;
 *  - a **convert-in** type (face) is never scanned from files; its dataset is
 *    whatever the converters into it produce (faces cropped out of the images),
 *    so its include rows are the converter rows and there is no native row. */
export interface OutputDraft {
  /** The ingestion category this row stands for, as a media `type_id`. */
  category: string;
  /** The `type_id` of the dataset this row produces: the category itself,
   *  or its conversion target for a convert-out category. */
  mediaType: string;
  checked: boolean;
  /** Conversion target for a convert-out category (`''` otherwise). */
  convertTarget: string;
  sourceSpecs: SourceSpec[];
  embedder: string;
  patchEmbedder: string;
  structuralEmbedder: string;
  clipper: string;
  clipperParams: Record<string, number | string>;
  cleaners: CleanerSelection[];
  /** Who set {@link checked}: `'user'` once its box is clicked, `'scan'` while
   *  the folder scan ticked it.  Unset on a row nobody ticked, and on one ticked
   *  as a choice the user made elsewhere (the single form's type, the saved
   *  Import Defaults kinds), which counts as theirs.  The scan re-decides only
   *  the rows it may: see {@link tickDetectedCategories}. */
  tickedBy?: 'scan' | 'user';
}

/** One `outputs` entry as `POST /api/dataset/import/<name>` (and the two
 *  local-upload routes) accept it. */
export interface OutputRequest {
  media_type: string;
  category: string;
  source_specs: SourceSpec[];
  embedder?: string;
  embedders?: string[];
  clipper?: string;
  clipper_params?: Record<string, number | string>;
  cleaners?: CleanerSelection[];
}

/** The converters-by-type map of *importer*, or one shared empty map.  Shared
 *  rather than a fresh `{}` per read because the pickers bind it straight into
 *  the editor's signal input, and a new object every change-detection pass
 *  reads as a change every pass. */
const NO_CONVERTERS_BY_TYPE: Record<string, ConverterInfo[]> = Object.freeze({});

export function convertersByTypeOf(importer: ImporterInfo | null | undefined): Record<string, ConverterInfo[]> {
  return (importer?.available_converters_by_media_type as Record<string, ConverterInfo[]> | undefined) || NO_CONVERTERS_BY_TYPE;
}

/** Whether the Multi-Dataset toggle is offered for *importer*: it must say so
 *  (`supports_multi_output`, true for every importer with a `media_type`
 *  field that has not opted out) - the demo importer, a pickle upload and the
 *  like have one fixed dataset and never get the toggle. */
export function isMultiOutputImporter(importer: ImporterInfo | null | undefined): boolean {
  return !!importer?.supports_multi_output;
}

function convertersInto(convertersByType: Record<string, ConverterInfo[]>, targetTypeId: string): ConverterInfo[] {
  return convertersByType[targetTypeId] || [];
}

function defaultParams(converter: ConverterInfo): Record<string, string> {
  const out: Record<string, string> = {};
  for (const f of converter.fields || []) out[f.key] = String(f.default ?? '');
  return out;
}

/** The categories the multi-dataset form lists, in registry order: every
 *  importable type, plus every convert-in type some converter can produce. */
export function multiOutputCategories(
  mediaTypes: MediaTypeInfo[],
  convertersByType: Record<string, ConverterInfo[]>,
): MediaTypeInfo[] {
  return mediaTypes.filter((mt) => {
    if (mt.importable !== false) return true;
    return mt.embeddable !== false && convertersInto(convertersByType, mt.type_id).length > 0;
  });
}

/** The dataset type a category produces when converted to *target* (or to its
 *  default target), with the matching source rows.  A plain embeddable
 *  category keeps its own type and a bare "include directly" row. */
export function sourceRowsFor(
  category: MediaTypeInfo,
  convertersByType: Record<string, ConverterInfo[]>,
  target = '',
): { mediaType: string; convertTarget: string; sourceSpecs: SourceSpec[] } {
  const typeId = category.type_id;
  const convertOut = category.embeddable === false && (category.converts_to?.length ?? 0) > 0;
  if (convertOut) {
    const to = target && category.converts_to!.includes(target) ? target : category.converts_to![0];
    const converter = convertersInto(convertersByType, to).find((c) => c.source_type === typeId);
    return {
      mediaType: to,
      convertTarget: to,
      sourceSpecs: [{ source_type: typeId, converter: converter?.name ?? `${typeId}2${to}`, params: converter ? defaultParams(converter) : {} }],
    };
  }
  if (category.importable === false) {
    // Convert-in: nothing of this type exists on disk; every converter into it
    // is a source row, and there is no native row.
    const rows = convertersInto(convertersByType, typeId).map((c) => ({
      source_type: c.source_type,
      converter: c.name,
      params: defaultParams(c),
    }));
    return { mediaType: typeId, convertTarget: '', sourceSpecs: rows };
  }
  return { mediaType: typeId, convertTarget: '', sourceSpecs: [{ source_type: typeId, converter: null, params: {} }] };
}

/** A fresh, unticked draft per category. */
export function buildOutputDrafts(
  mediaTypes: MediaTypeInfo[],
  convertersByType: Record<string, ConverterInfo[]>,
): OutputDraft[] {
  return multiOutputCategories(mediaTypes, convertersByType).map((mt) => ({
    category: mt.type_id,
    checked: false,
    embedder: '',
    patchEmbedder: '',
    structuralEmbedder: '',
    clipper: '',
    clipperParams: {},
    cleaners: [],
    ...sourceRowsFor(mt, convertersByType),
  }));
}

/** Whether *draft*'s tick is the user's to keep: clicked, or ticked as a
 *  choice they made elsewhere (any tick the scan did not make). */
function userDecided(draft: OutputDraft): boolean {
  return draft.tickedBy === 'user' || (draft.checked && draft.tickedBy !== 'scan');
}

/** Whether *draft* takes *category*'s files in through one of its include rows
 *  (an Image row with a Video → Images row takes the videos in as frames).
 *  Only a row of an importable category counts: a convert-in row (Face) is
 *  converter rows by construction, and its crops are something made from the
 *  images, not the place they go. */
function takesIn(draft: OutputDraft, category: string, mediaTypes: MediaTypeInfo[]): boolean {
  if (draft.category === category) return false;
  if (mediaTypes.find((m) => m.type_id === draft.category)?.importable === false) return false;
  return draft.sourceSpecs.some((s) => !!s.converter && s.source_type === category);
}

/** Tick every category the folder scan found files of, unless a row that will
 *  make a dataset already takes that category's files in through a converter.
 *
 *  The exception is #5747: with Video → Images on the Image row the videos
 *  are frames of the image dataset, and ticking Video as well made a second
 *  dataset of the same files, one that needs a video model.
 *
 *  A row the user decided (see {@link OutputDraft.tickedBy}) is never touched.
 *  Every other row is re-decided from the scan, so calling this again after a
 *  row's include rows change unticks a category that is now taken in, and
 *  ticks one again once nothing takes it in.  A convert-in category (which no
 *  scan can find, having no file extensions) is never ticked by the scan. */
export function tickDetectedCategories(
  drafts: OutputDraft[],
  detection: DetectMediaTypeResponse | null,
  mediaTypes: MediaTypeInfo[],
): OutputDraft[] {
  if (!detection) return drafts;
  const counts = detection.counts_by_type || {};
  const decided = new Map<string, boolean>();
  const deciding = new Set<string>();
  // Whether *draft* ends up ticked.  A taker counts only if it is itself
  // ticked; on a cycle (two rows taking each other in) the scan alone decides,
  // so the first row reached keeps its tick and takes the other in.
  const ticks = (draft: OutputDraft): boolean => {
    if (userDecided(draft)) return draft.checked;
    const found = (counts[draft.category] ?? 0) > 0;
    if (deciding.has(draft.category)) return found;
    const known = decided.get(draft.category);
    if (known !== undefined) return known;
    deciding.add(draft.category);
    const result = found && !drafts.some((other) => takesIn(other, draft.category, mediaTypes) && ticks(other));
    deciding.delete(draft.category);
    decided.set(draft.category, result);
    return result;
  };
  let changed = false;
  const next = drafts.map((d) => {
    if (userDecided(d)) return d;
    const checked = ticks(d);
    const tickedBy = checked ? ('scan' as const) : undefined;
    if (checked === d.checked && tickedBy === d.tickedBy) return d;
    changed = true;
    return { ...d, checked, tickedBy };
  });
  return changed ? next : drafts;
}

/** Files of a category the last scan found, for the row's count hint. */
export function detectedCount(detection: DetectMediaTypeResponse | null, category: string): number {
  return detection?.counts_by_type?.[category] ?? 0;
}

/** Tick exactly *category* (the type the single-dataset form had picked), so
 *  the multi form opens with the dataset the user was already about to make. */
export function tickCategory(drafts: OutputDraft[], category: string): OutputDraft[] {
  return drafts.map((d) => (d.category === category ? { ...d, checked: true } : d));
}

/** The Multi-Dataset rows of a demo of *demoType*: the demo's own type when
 *  it is embeddable, then each type a converter makes from it (*targets*:
 *  face, text…, named ``<demo type>2<target>`` as the demo picker's Convert to
 *  names them).  Every row reads the demo's own files alone, so the datasets
 *  it makes are one import, linked: a face finds the photo it was cut from.
 *  A row is keyed by the type of dataset it makes.  The demo's own type starts
 *  ticked, with *tick*, what the single-dataset form had picked to convert to
 *  (the first row when the demo has no type of its own to keep). */
export function demoOutputDrafts(mediaTypes: MediaTypeInfo[], demoType: string, targets: string[], tick = ''): OutputDraft[] {
  const native = mediaTypes.find((m) => m.type_id === demoType)?.embeddable !== false;
  const rows = [...(native ? [demoType] : []), ...targets.filter((t) => t !== demoType)];
  const ticked = new Set([native ? demoType : tick || rows[0], tick]);
  return rows.map((typeId) => ({
    category: typeId,
    mediaType: typeId,
    checked: ticked.has(typeId),
    convertTarget: '',
    sourceSpecs: [{ source_type: demoType, converter: typeId === demoType ? null : `${demoType}2${typeId}`, params: {} }],
    embedder: '',
    patchEmbedder: '',
    structuralEmbedder: '',
    clipper: '',
    clipperParams: {},
    cleaners: [],
  }));
}

/** A row's label: its category's media-type name (``"Image"``), or the raw
 *  ``type_id`` before the media types have loaded. */
export function categoryLabel(mediaTypes: MediaTypeInfo[], category: string): string {
  return mediaTypes.find((m) => m.type_id === category)?.name.trim() || category;
}

/** The ticked rows' labels, joined (``"Image, Document"``), or ``''`` when
 *  none is ticked: the summary that stands in for the media-type dropdown
 *  while the list itself sits under Advanced (#5230). */
export function checkedKindsSummary(drafts: OutputDraft[], mediaTypes: MediaTypeInfo[]): string {
  return drafts
    .filter((d) => d.checked)
    .map((d) => categoryLabel(mediaTypes, d.category))
    .join(', ');
}

/** The request entry for one ticked draft. */
export function draftToOutputRequest(draft: OutputDraft): OutputRequest {
  const out: OutputRequest = {
    media_type: draft.mediaType,
    category: draft.category,
    source_specs: draft.sourceSpecs,
  };
  if (draft.embedder) out.embedder = draft.embedder;
  const embedders = composeEmbedders(draft.embedder, draft.patchEmbedder, draft.structuralEmbedder);
  if (embedders) out.embedders = embedders;
  if (draft.clipper) {
    out.clipper = draft.clipper;
    if (Object.keys(draft.clipperParams).length > 0) out.clipper_params = { ...draft.clipperParams };
  }
  if (draft.cleaners.length > 0) out.cleaners = draft.cleaners;
  return out;
}

/** The `outputs` list for a submit: every ticked draft, in category order. */
export function outputsFromDrafts(drafts: OutputDraft[]): OutputRequest[] {
  return drafts.filter((d) => d.checked).map(draftToOutputRequest);
}
