import { ConverterInfo, DetectMediaTypeResponse, MediaTypeInfo } from '../../../../../models/api.models';
import {
  buildOutputDrafts,
  categoryLabel,
  checkedKindsSummary,
  demoOutputDrafts,
  detectedCount,
  draftToOutputRequest,
  isMultiOutputImporter,
  multiOutputCategories,
  outputsFromDrafts,
  sourceRowsFor,
  tickCategory,
  tickDetectedCategories,
} from './multi-output.util';

describe('multi-output.util', () => {
  const mediaTypes: MediaTypeInfo[] = [
    { type_id: 'audio', name: 'Audio', importable: true, embeddable: true, converts_to: [] } as MediaTypeInfo,
    { type_id: 'document', name: 'Document', importable: true, embeddable: false, converts_to: ['image', 'text'] } as MediaTypeInfo,
    { type_id: 'face', name: 'Face', importable: false, embeddable: true, converts_to: [] } as MediaTypeInfo,
    { type_id: 'image', name: 'Image', importable: true, embeddable: true, converts_to: [] } as MediaTypeInfo,
    { type_id: 'hologram', name: 'Hologram', importable: false, embeddable: true, converts_to: [] } as MediaTypeInfo,
  ];
  const convertersByType: Record<string, ConverterInfo[]> = {
    image: [
      { name: 'document2image', source_type: 'document', target_type: 'image', fields: [{ key: 'dpi', field_type: 'number', default: '72' }] } as ConverterInfo,
      { name: 'video2image', source_type: 'video', target_type: 'image', fields: [] } as ConverterInfo,
    ],
    text: [{ name: 'document2text', source_type: 'document', target_type: 'text', fields: [] } as ConverterInfo],
    face: [{ name: 'image2face', source_type: 'image', target_type: 'face', fields: [] } as ConverterInfo],
  };

  it('isMultiOutputImporter reads the importer flag', () => {
    expect(isMultiOutputImporter({ supports_multi_output: true } as any)).toBe(true);
    expect(isMultiOutputImporter({ supports_multi_output: false } as any)).toBe(false);
    expect(isMultiOutputImporter({} as any)).toBe(false);
    expect(isMultiOutputImporter(null)).toBe(false);
  });

  it('lists importable categories plus convert-in types a converter can produce', () => {
    expect(multiOutputCategories(mediaTypes, convertersByType).map((m) => m.type_id)).toEqual([
      'audio',
      'document',
      'face',
      'image',
    ]);
  });

  describe('sourceRowsFor', () => {
    it('an embeddable category keeps its type with a direct row', () => {
      expect(sourceRowsFor(mediaTypes[3], convertersByType)).toEqual({
        mediaType: 'image',
        convertTarget: '',
        sourceSpecs: [{ source_type: 'image', converter: null, params: {} }],
      });
    });

    it('a convert-out category becomes a dataset of its default target', () => {
      expect(sourceRowsFor(mediaTypes[1], convertersByType)).toEqual({
        mediaType: 'image',
        convertTarget: 'image',
        sourceSpecs: [{ source_type: 'document', converter: 'document2image', params: { dpi: '72' } }],
      });
    });

    it('a convert-out category follows the chosen target', () => {
      expect(sourceRowsFor(mediaTypes[1], convertersByType, 'text')).toEqual({
        mediaType: 'text',
        convertTarget: 'text',
        sourceSpecs: [{ source_type: 'document', converter: 'document2text', params: {} }],
      });
    });

    it('a convert-in category is fed by every converter into it, with no native row', () => {
      expect(sourceRowsFor(mediaTypes[2], convertersByType)).toEqual({
        mediaType: 'face',
        convertTarget: '',
        sourceSpecs: [{ source_type: 'image', converter: 'image2face', params: {} }],
      });
    });
  });

  it('buildOutputDrafts seeds one unticked row per category', () => {
    const drafts = buildOutputDrafts(mediaTypes, convertersByType);
    expect(drafts.map((d) => [d.category, d.mediaType, d.checked])).toEqual([
      ['audio', 'audio', false],
      ['document', 'image', false],
      ['face', 'face', false],
      ['image', 'image', false],
    ]);
    expect(drafts.every((d) => d.embedder === '' && d.clipper === '' && d.cleaners.length === 0)).toBe(true);
  });

  it('tickDetectedCategories ticks what the scan found and leaves the rest alone', () => {
    const detection: DetectMediaTypeResponse = {
      sample_size: 5,
      counts_by_type: { image: 3, document: 2 },
      extensions: {},
      dominant: 'image',
      truncated: false,
    };
    const drafts = tickCategory(buildOutputDrafts(mediaTypes, convertersByType), 'audio');
    const ticked = tickDetectedCategories(drafts, detection, mediaTypes);
    expect(ticked.filter((d) => d.checked).map((d) => d.category)).toEqual(['audio', 'document', 'image']);
    expect(ticked.find((d) => d.category === 'image')?.tickedBy).toBe('scan');
    expect(ticked.find((d) => d.category === 'audio')?.tickedBy).toBeUndefined();
    expect(tickDetectedCategories(drafts, null, mediaTypes)).toBe(drafts);
    expect(tickDetectedCategories(ticked, detection, mediaTypes)).toBe(ticked);
    expect(detectedCount(detection, 'document')).toBe(2);
    expect(detectedCount(detection, 'face')).toBe(0);
    expect(detectedCount(null, 'image')).toBe(0);
  });

  describe('tickDetectedCategories and the rows that take a category in (#5747)', () => {
    const withVideo: MediaTypeInfo[] = [
      { type_id: 'audio', name: 'Audio', importable: true, embeddable: true, converts_to: [] } as MediaTypeInfo,
      { type_id: 'face', name: 'Face', importable: false, embeddable: true, converts_to: [] } as MediaTypeInfo,
      { type_id: 'image', name: 'Image', importable: true, embeddable: true, converts_to: [] } as MediaTypeInfo,
      { type_id: 'video', name: 'Video', importable: true, embeddable: true, converts_to: [] } as MediaTypeInfo,
    ];
    const converters: Record<string, ConverterInfo[]> = {
      image: [
        { name: 'video2image', source_type: 'video', target_type: 'image', fields: [] } as ConverterInfo,
        { name: 'audio2image', source_type: 'audio', target_type: 'image', fields: [] } as ConverterInfo,
      ],
      audio: [{ name: 'video2audio', source_type: 'video', target_type: 'audio', fields: [] } as ConverterInfo],
      face: [{ name: 'image2face', source_type: 'image', target_type: 'face', fields: [] } as ConverterInfo],
    };
    const scan = (counts: Record<string, number>): DetectMediaTypeResponse => ({
      sample_size: 10,
      counts_by_type: counts,
      extensions: {},
      dominant: 'image',
      truncated: false,
    });
    const videoRow = { source_type: 'video', converter: 'video2image', params: {} };
    const ticked = (drafts: { category: string; checked: boolean }[]) => drafts.filter((d) => d.checked).map((d) => d.category);
    const including = (drafts: ReturnType<typeof buildOutputDrafts>, category: string, extra: object[]) =>
      drafts.map((d) => (d.category === category ? { ...d, sourceSpecs: [...d.sourceSpecs, ...(extra as never[])] } : d));

    it('leaves Video unticked when the Image row turns the videos into frames', () => {
      const drafts = including(tickCategory(buildOutputDrafts(withVideo, converters), 'image'), 'image', [videoRow]);
      expect(ticked(tickDetectedCategories(drafts, scan({ image: 3, video: 2 }), withVideo))).toEqual(['image']);
    });

    it('still ticks Video when nothing takes the videos in', () => {
      const drafts = tickCategory(buildOutputDrafts(withVideo, converters), 'image');
      expect(ticked(tickDetectedCategories(drafts, scan({ image: 3, video: 2 }), withVideo))).toEqual(['image', 'video']);
    });

    it('re-decides a scan tick when a row starts or stops taking the category in', () => {
      const base = tickDetectedCategories(tickCategory(buildOutputDrafts(withVideo, converters), 'image'), scan({ image: 3, video: 2 }), withVideo);
      const takenIn = tickDetectedCategories(including(base, 'image', [videoRow]), scan({ image: 3, video: 2 }), withVideo);
      expect(ticked(takenIn)).toEqual(['image']);
      const released = takenIn.map((d) => (d.category === 'image' ? { ...d, sourceSpecs: d.sourceSpecs.filter((s) => !s.converter) } : d));
      expect(ticked(tickDetectedCategories(released, scan({ image: 3, video: 2 }), withVideo))).toEqual(['image', 'video']);
    });

    it('a row taking the category in counts only while it is itself ticked', () => {
      const drafts = including(buildOutputDrafts(withVideo, converters), 'image', [videoRow]).map((d) =>
        d.category === 'image' ? { ...d, tickedBy: 'user' as const } : d,
      );
      expect(ticked(tickDetectedCategories(drafts, scan({ image: 3, video: 2 }), withVideo))).toEqual(['video']);
    });

    it('never touches a row the user ticked or unticked', () => {
      const drafts = including(tickCategory(buildOutputDrafts(withVideo, converters), 'image'), 'image', [videoRow]);
      const userTicked = drafts.map((d) => (d.category === 'video' ? { ...d, checked: true, tickedBy: 'user' as const } : d));
      expect(ticked(tickDetectedCategories(userTicked, scan({ image: 3, video: 2 }), withVideo))).toEqual(['image', 'video']);
      const plain = tickCategory(buildOutputDrafts(withVideo, converters), 'image');
      const userUnticked = plain.map((d) => (d.category === 'video' ? { ...d, tickedBy: 'user' as const } : d));
      expect(ticked(tickDetectedCategories(userUnticked, scan({ image: 3, video: 2 }), withVideo))).toEqual(['image']);
    });

    it('a Face row cutting faces out of the images does not keep Image unticked', () => {
      const drafts = buildOutputDrafts(withVideo, converters).map((d) => (d.category === 'face' ? { ...d, checked: true } : d));
      expect(ticked(tickDetectedCategories(drafts, scan({ image: 3 }), withVideo))).toEqual(['face', 'image']);
    });

    it('a category taken in only by a row the scan left unticked is ticked', () => {
      // Image takes the audio in; Audio would take the videos in, but is not
      // ticked, so nothing takes the videos and Video is ticked.
      const drafts = including(
        including(tickCategory(buildOutputDrafts(withVideo, converters), 'image'), 'image', [
          { source_type: 'audio', converter: 'audio2image', params: {} },
        ]),
        'audio',
        [{ source_type: 'video', converter: 'video2audio', params: {} }],
      );
      expect(ticked(tickDetectedCategories(drafts, scan({ image: 3, audio: 2, video: 1 }), withVideo))).toEqual(['image', 'video']);
    });
  });

  describe('demoOutputDrafts', () => {
    const rows = (drafts: ReturnType<typeof demoOutputDrafts>) =>
      drafts.map((d) => [d.category, d.mediaType, d.checked, d.sourceSpecs[0].converter]);

    it('an image demo: its photos ticked, then each type a converter makes from them', () => {
      expect(rows(demoOutputDrafts(mediaTypes, 'image', ['face']))).toEqual([
        ['image', 'image', true, null],
        ['face', 'face', false, 'image2face'],
      ]);
    });

    it('every row reads the demo own files', () => {
      const drafts = demoOutputDrafts(mediaTypes, 'image', ['face', 'text']);
      expect(drafts.every((d) => d.sourceSpecs.length === 1 && d.sourceSpecs[0].source_type === 'image')).toBe(true);
    });

    it('ticks what the single form was converting to', () => {
      expect(demoOutputDrafts(mediaTypes, 'image', ['face'], 'face').map((d) => d.checked)).toEqual([true, true]);
    });

    it('a demo with no type of its own to keep offers only its conversions', () => {
      expect(rows(demoOutputDrafts(mediaTypes, 'document', ['image', 'text'], 'text'))).toEqual([
        ['image', 'image', false, 'document2image'],
        ['text', 'text', true, 'document2text'],
      ]);
      expect(demoOutputDrafts(mediaTypes, 'document', ['image', 'text']).map((d) => d.checked)).toEqual([true, false]);
    });
  });

  describe('draftToOutputRequest', () => {
    const base = buildOutputDrafts(mediaTypes, convertersByType);

    it('sends only what is set', () => {
      const image = base.find((d) => d.category === 'image')!;
      expect(draftToOutputRequest(image)).toEqual({
        media_type: 'image',
        category: 'image',
        source_specs: [{ source_type: 'image', converter: null, params: {} }],
      });
    });

    it('carries the per-dataset settings and composes the embedder trio', () => {
      const document = base.find((d) => d.category === 'document')!;
      const request = draftToOutputRequest({
        ...document,
        embedder: 'siglip',
        patchEmbedder: 'dinov3',
        structuralEmbedder: '',
        clipper: 'image_default',
        clipperParams: { tiles: 4 },
        cleaners: [{ name: 'exif', params: {} }],
      });
      expect(request).toEqual({
        media_type: 'image',
        category: 'document',
        source_specs: [{ source_type: 'document', converter: 'document2image', params: { dpi: '72' } }],
        embedder: 'siglip',
        embedders: ['siglip', 'dinov3'],
        clipper: 'image_default',
        clipper_params: { tiles: 4 },
        cleaners: [{ name: 'exif', params: {} }],
      });
    });

    it('outputsFromDrafts keeps ticked rows in category order', () => {
      const drafts = tickCategory(tickCategory(base, 'image'), 'audio');
      expect(outputsFromDrafts(drafts).map((o) => o.category)).toEqual(['audio', 'image']);
    });
  });

  it('categoryLabel names the media type, or falls back to its id', () => {
    expect(categoryLabel(mediaTypes, 'document')).toBe('Document');
    expect(categoryLabel([], 'document')).toBe('document');
  });

  it('checkedKindsSummary joins the ticked rows in category order, or is empty', () => {
    const base = buildOutputDrafts(mediaTypes, convertersByType);
    expect(checkedKindsSummary(base, mediaTypes)).toBe('');
    const drafts = tickCategory(tickCategory(base, 'image'), 'audio');
    expect(checkedKindsSummary(drafts, mediaTypes)).toBe('Audio, Image');
  });
});
