
import { HttpTestingController } from '@angular/common/http/testing';
import type { WritableSignal } from '@angular/core';
import { ComponentFixture, TestBed } from '@angular/core/testing';

import { CenterPanelComponent } from './center-panel.component';
import { EmbedderInfo, Media } from '../../models/api.models';
import { RegionBox } from './image-viewer/image-viewer.component';
import type { StrayLabelVote } from './stray-label/stray-label.component';
import { ANIMATIONS_OFF_CLASS, ANIMATIONS_ON_CLASS } from '../../utils/reduced-motion';
import { configureZoneless } from '../../testing/zoneless-testbed';
import { settleZoneless } from '../../testing/settle-resource';
import { provideRouter, Router } from '@angular/router';
import { provideHttpTesting } from '../../testing/test-providers';
import { voteBodyWithoutProvenance } from '../../testing/mocks';
import { MediaTypeCapabilityService } from '../../services/media-type-capability.service';
import { SettingsStateService } from '../../services/settings-state.service';
import { ActiveContextService } from '../../services/active-context.service';

/**
 * Zoneless staleness canary for the center panel.
 * Phase 1.2 dropped the `zone.run(...)` re-entries from
 * `KeyboardService`, moving the change-detection trigger to this consumer, whose
 * shortcut-driven state (`isVoting`/`spinningVote`/`swipeClass`/`undoToastText`/
 * `volume`/`pendingBadConfirm` + the settings mirror) is now signalized.
 *
 * This spec runs under a zoneless `TestBed` and drives the component through the
 * *production channel* — a real `keydown` dispatched on `document` (handled by the
 * live `KeyboardService` listener, NOT a bound template event) — then asserts on
 * the rendered DOM after `settleZoneless()` with NO manual `detectChanges()`. The
 * keyboard callback and the vote/undo HTTP `.subscribe()` callbacks are all
 * un-bound, so if any of those state writes were a plain field instead of a signal
 * the scheduler would never be notified and the DOM would stay stale — failing
 * these assertions.
 */
describe('CenterPanelComponent (zoneless keyboard canary)', () => {
  let fixture: ComponentFixture<CenterPanelComponent>;
  let component: CenterPanelComponent;
  let httpMock: HttpTestingController;

  // Document media keeps the viewer fully inert in jsdom: it only sets a
  // sanitized iframe URL — no HTTP, no Loading placeholder (text viewer's
  // NG0100), no native `fetch()` of a relative URL (audio/video) and no
  // ViewChild settling quirk (image). The viewer is incidental here — the
  // assertions are on the always-rendered voting overlay / undo toast.
  const mockMedia: Media = {
    id: 1,
    media_type: 'document',
    filename: 'test.pdf',
    md5: 'abc123',
    custom_metadata: {},
  };

  beforeEach(async () => {
    configureZoneless({
      imports: [CenterPanelComponent],
      providers: [...provideHttpTesting(), provideRouter([])],
    });
    fixture = TestBed.createComponent(CenterPanelComponent);
    component = fixture.componentInstance;
    httpMock = TestBed.inject(HttpTestingController);

    // `media` is a decorator @Input; set it through `setInput` (the same channel
    // the parent's binding uses) so the write schedules CD.
    fixture.componentRef.setInput('media', mockMedia);
    await settleZoneless(fixture);

    // init() wires the keyboard subscription + starts the document listener and
    // kicks the settings/embedders loads. The settings GET is driven by an
    // `rxResource`; while it is loading the zoneless app stays unstable, so we
    // must NOT `whenStable()` until it is flushed. Drain a macrotask + tick to
    // let the GETs be issued, flush them, THEN settle. show_animations:'hide'
    // takes the non-animated vote branch (no dangling timers) and is the
    // production path for "reduce motion".
    component.init();
    await new Promise<void>((resolve) => setTimeout(resolve));
    TestBed.tick();
    for (const req of httpMock.match((r) => r.url.includes('settings'))) {
      req.flush({ show_animations: 'hide' });
    }
    for (const req of httpMock.match((r) => r.url.includes('embedders'))) {
      req.flush({ embedders: [] });
    }
    httpMock.match('/api/media-types').forEach((req) => req.flush({ media_types: [] }));
    await settleZoneless(fixture);
  });

  afterEach(() => {
    fixture.destroy();
    httpMock.verify();
    // The settings effect mirrors show_animations:'hide' onto <html>; undo it so
    // the class does not leak into other specs in the same jsdom document.
    document.documentElement.classList.remove(ANIMATIONS_OFF_CLASS);
  });

  function votingOverlay(): HTMLElement {
    return fixture.nativeElement.querySelector('vt-voting-overlay');
  }

  it('renders the vote as cast after a keyboard ArrowRight, with no manual detectChanges', async () => {
    expect(votingOverlay().querySelector('.btn-good.voted')).toBeNull();

    // Production channel: a real → keypress, handled by the live KeyboardService
    // listener (un-bound document callback), dispatches a 'vote' action that the
    // component's subscription turns into castVote('good').
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
    await settleZoneless(fixture);

    // The optimistic vote POST; its response callback flips `isVoting` (a signal)
    // back, which is the only thing that can schedule CD for the un-bound chain.
    httpMock.expectOne('/api/medias/1/vote').flush({ state: 'good', click_time: 1 });
    await settleZoneless(fixture);

    expect(component.voteState.goodVotes.has(1)).toBe(true);
    // If `isVoting`/the vote state weren't signalized, this would still be null.
    expect(votingOverlay().querySelector('.btn-good.voted')).not.toBeNull();
  });

  // #5578: a received detector's labels are its owner's. The vote keys and
  // undo do nothing, and the overlay says so with a Fork the host answers.
  it('takes no keyboard vote or undo on a read-only detector, and forwards the Fork', async () => {
    fixture.componentRef.setInput('readOnly', true);
    await settleZoneless(fixture);

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'z', ctrlKey: true }));
    await settleZoneless(fixture);
    httpMock.expectNone('/api/medias/1/vote');

    expect((votingOverlay().querySelector('.btn-good') as HTMLButtonElement).disabled).toBe(true);
    expect(votingOverlay().querySelector('.read-only-hint')?.textContent).toContain('Read-only: fork to edit');
    let forked = 0;
    component.forkRequested.subscribe(() => forked++);
    (votingOverlay().querySelector('.fork-btn') as HTMLButtonElement).click();
    expect(forked).toBe(1);
  });

  // #5769: a stored label whose item is not in the dataset is shown in place
  // of the item, ahead of the "nothing left" pane, and the vote keys go to it:
  // a flip at once, a removal only on the second press.
  it('routes the vote keys to a stray label, never to the item underneath', async () => {
    const strayVotes: StrayLabelVote[] = [];
    component.strayLabelVoted.subscribe((v) => strayVotes.push(v));
    fixture.componentRef.setInput('exhausted', true);
    fixture.componentRef.setInput('strayLabel', {
      id: 'e1',
      name: 'sunset.jpg',
      label: 'good',
      thumbnailUrl: '',
      isAudio: false,
      fallbackIcon: '\u25A1',
      blurred: false,
    });
    await settleZoneless(fixture);
    const el: HTMLElement = fixture.nativeElement;
    expect(el.querySelector('vt-stray-label')?.textContent).toContain('sunset.jpg');
    expect(el.querySelector('.exhausted-pane')).toBeNull();
    expect(el.querySelector('vt-document-viewer')).toBeNull();
    expect(el.querySelector('.metadata-tray')).toBeNull();

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft' }));
    await settleZoneless(fixture);
    expect(strayVotes).toEqual([{ id: 'e1', vote: 'bad' }]);

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
    await settleZoneless(fixture);
    expect(strayVotes).toHaveLength(1);
    expect(el.querySelector('.stray-confirm-hint')).not.toBeNull();
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
    await settleZoneless(fixture);
    expect(strayVotes).toEqual([{ id: 'e1', vote: 'bad' }, { id: 'e1', vote: 'good' }]);
    httpMock.expectNone('/api/medias/1/vote');

    // Dropped, the pane goes back to what it showed before.
    fixture.componentRef.setInput('exhausted', false);
    fixture.componentRef.setInput('strayLabel', null);
    await settleZoneless(fixture);
    expect(el.querySelector('vt-stray-label')).toBeNull();
    expect(el.querySelector('vt-document-viewer')).not.toBeNull();
  });

  it('shows the undo toast after a keyboard Cmd/Ctrl-Z, with no manual detectChanges', async () => {
    // Land a vote first so the undo stack has an entry to pop.
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
    await settleZoneless(fixture);
    httpMock.expectOne('/api/medias/1/vote').flush({ state: 'good', click_time: 1 });
    await settleZoneless(fixture);

    expect(fixture.nativeElement.querySelector('.undo-toast')).toBeNull();

    // Ctrl-Z → KeyboardService emits {type:'undo'} → voteState.undo() emits on
    // toast$, whose un-bound subscription writes the `undoToastText` signal.
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'z', ctrlKey: true }));
    await settleZoneless(fixture);
    // undo() re-POSTs the reverted target ('none'); flush it.
    httpMock.expectOne('/api/medias/1/vote').flush({ state: 'none', click_time: 2 });
    await settleZoneless(fixture);

    const toast = fixture.nativeElement.querySelector('.undo-toast');
    expect(toast).not.toBeNull();
    expect(toast!.textContent).toContain('Undid vote on test.pdf');
  });

  /**
   * #3887: `exhausted` is deliberately *not* routed through `disabled`, which
   * also gates undo/redo. Un-voting an item is what makes the queue non-empty
   * again, so it is the way out of an exhausted queue and has to keep working
   * while the pane is showing the "nothing left" message.
   */
  it('blocks a keyboard vote but not a keyboard undo while exhausted', async () => {
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
    await settleZoneless(fixture);
    httpMock.expectOne('/api/medias/1/vote').flush({ state: 'good', click_time: 1 });
    await settleZoneless(fixture);

    fixture.componentRef.setInput('exhausted', true);
    await settleZoneless(fixture);

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft' }));
    await settleZoneless(fixture);
    expect(httpMock.match('/api/medias/1/vote').length).toBe(0);

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'z', ctrlKey: true }));
    await settleZoneless(fixture);
    httpMock.expectOne('/api/medias/1/vote').flush({ state: 'none', click_time: 2 });
    await settleZoneless(fixture);

    expect(component.voteState.goodVotes.has(1)).toBe(false);
  });

  /**
   * Down/Up emit the navigation request rather than acting on it: the host owns
   * the selection and the "next unlabeled" rule (#4032). They stay live while
   * the queue is exhausted — walking back to a voted item is one of the ways
   * out of that pane — and go quiet while the host is mid-score (`disabled`).
   */
  it('emits navigation on ArrowDown / ArrowUp, including while exhausted', async () => {
    const seen: string[] = [];
    fixture.componentRef.instance.navigateRequested.subscribe((d) => seen.push(d));

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown' }));
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp' }));
    await settleZoneless(fixture);
    expect(seen).toEqual(['back', 'forward']);

    fixture.componentRef.setInput('exhausted', true);
    await settleZoneless(fixture);
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown' }));
    await settleZoneless(fixture);
    expect(seen).toEqual(['back', 'forward', 'back']);

    fixture.componentRef.setInput('disabled', true);
    await settleZoneless(fixture);
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown' }));
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp' }));
    await settleZoneless(fixture);
    expect(seen).toEqual(['back', 'forward', 'back']);
  });

  it('adjusts volume on Shift+ArrowUp / Shift+ArrowDown', async () => {
    const start = component.volume();
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', shiftKey: true }));
    await settleZoneless(fixture);
    for (const req of httpMock.match((r) => r.url.includes('settings'))) req.flush({});
    expect(component.volume()).toBeCloseTo(start - 0.05, 5);

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', shiftKey: true }));
    await settleZoneless(fixture);
    for (const req of httpMock.match((r) => r.url.includes('settings'))) req.flush({});
    expect(component.volume()).toBeCloseTo(start, 5);
  });

  it('blurs the video on the B key, as it does an image (#5698)', async () => {
    TestBed.inject(ActiveContextService).setActivePair('ds', 'det');
    fixture.componentRef.setInput('media', { ...mockMedia, media_type: 'video', filename: 'clip.mp4' });
    await settleZoneless(fixture);
    httpMock.match('/api/medias/blurred').forEach((req) => req.flush({ ids: [] }));
    await settleZoneless(fixture);

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'b' }));
    await settleZoneless(fixture);
    const write = httpMock.expectOne((r) => r.method === 'PUT' && r.url === `/api/medias/${mockMedia.id}/blur`);
    expect(write.request.body).toEqual({ blurred: true });
    write.flush({ ok: true, id: mockMedia.id, blurred: true });
    await settleZoneless(fixture);
    expect(fixture.nativeElement.querySelector('video').classList).toContain('video-blurred');
  });
});

describe('CenterPanelComponent', () => {
  let component: CenterPanelComponent;
  let fixture: ComponentFixture<CenterPanelComponent>;
  let httpMock: HttpTestingController;

  const mockMedia: Media = {
    id: 1,
    media_type: 'audio',
    filename: 'test.wav',
    md5: 'abc123',
    custom_metadata: {},
  };

  beforeEach(async () => {
    await configureZoneless({
      imports: [CenterPanelComponent],
      providers: [...provideHttpTesting()],
    }).compileComponents();
    fixture = TestBed.createComponent(CenterPanelComponent);
    component = fixture.componentInstance;
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });

  it('should show placeholder when no media selected', () => {
    TestBed.tick();
    expect(fixture.nativeElement.textContent).toContain('Select a media item to view');
  });

  it('should show audio player for audio media', () => {
    fixture.componentRef.setInput('media', mockMedia);
    TestBed.tick();
    expect(fixture.nativeElement.querySelector('vt-audio-player')).toBeTruthy();
  });

  it('should show image viewer for image media', () => {
    fixture.componentRef.setInput('media', { ...mockMedia, media_type: 'image' });
    // The image-view-controls block gates on the `imageViewer` view query, now a
    // signal: it resolves after the first pass and schedules a clean follow-up
    // render, so no NG0100 workaround is needed.
    TestBed.tick();
    expect(fixture.nativeElement.querySelector('vt-image-viewer')).toBeTruthy();
  });

  it('should show video player for video media', () => {
    fixture.componentRef.setInput('media', { ...mockMedia, media_type: 'video' });
    TestBed.tick();
    expect(fixture.nativeElement.querySelector('vt-video-player')).toBeTruthy();
  });

  it('should show text viewer for text media', () => {
    fixture.componentRef.setInput('media', { ...mockMedia, media_type: 'text' });
    TestBed.tick();
    expect(fixture.nativeElement.querySelector('vt-text-viewer')).toBeTruthy();
    // The rendered text-viewer fetches its paragraph on init; flush it so the
    // afterEach httpMock.verify() sees no dangling request.
    httpMock.expectOne('/api/medias/1/text').flush({ text: '', paragraphs: [] });
  });

  it('should show document viewer for document media', () => {
    fixture.componentRef.setInput('media', { ...mockMedia, media_type: 'document' });
    TestBed.tick();
    expect(fixture.nativeElement.querySelector('vt-document-viewer')).toBeTruthy();
  });

  // Blur / Unblur on a video (#5698): the player has no toolbar, so the item
  // tools carry its button (the B key is in the canary above).
  it('gives a video its Blur button under it', async () => {
    TestBed.inject(ActiveContextService).setActivePair('ds', 'det');
    fixture.componentRef.setInput('media', { ...mockMedia, media_type: 'video', filename: 'clip.mp4' });
    await settleZoneless(fixture);
    httpMock.match('/api/medias/blurred').forEach((req) => req.flush({ ids: [] }));
    await settleZoneless(fixture);
    const button = fixture.nativeElement.querySelector('.video-tools [data-metric="videoBlur"]') as HTMLButtonElement;
    expect(button.textContent!.trim()).toBe('Blur');

    button.click();
    await settleZoneless(fixture);
    const write = httpMock.expectOne((r) => r.method === 'PUT' && r.url === '/api/medias/1/blur');
    expect(write.request.body).toEqual({ blurred: true });
    write.flush({ ok: true, id: 1, blurred: true });
    await settleZoneless(fixture);
    expect(button.textContent!.trim()).toBe('Unblur');
    expect(fixture.nativeElement.querySelector('video').classList).toContain('video-blurred');
  });

  it('gives an image no second Blur button in the item tools', async () => {
    TestBed.inject(ActiveContextService).setActivePair('ds', 'det');
    fixture.componentRef.setInput('media', { ...mockMedia, media_type: 'image', filename: 'a.jpg' });
    await settleZoneless(fixture);
    httpMock.match('/api/medias/blurred').forEach((req) => req.flush({ ids: [] }));
    await settleZoneless(fixture);
    expect(fixture.nativeElement.querySelector('.video-tools')).toBeNull();
    expect(fixture.nativeElement.querySelectorAll('[data-metric="imageBlur"]').length).toBe(1);
  });

  /**
   * #4771: a face crop fell to `@default`, the document viewer, whose
   * `<object>` clipped it to a 300×150 box with no image toolbar. A type with
   * no viewer of its own now goes by the served `has_thumbnail`.
   */
  describe('a type with no viewer of its own (#4771)', () => {
    const faceMedia: Media = { ...mockMedia, media_type: 'face', filename: 'face_0.png', embedder: 'face' };

    function toolbar(): HTMLElement | null {
      return fixture.nativeElement.querySelector('.image-view-controls');
    }

    function loadRegistry(): void {
      TestBed.inject(MediaTypeCapabilityService).ensureLoaded();
      httpMock.expectOne('/api/media-types').flush({
        media_types: [
          { type_id: 'face', name: 'Face', has_thumbnail: true, importable: false },
          { type_id: 'point_cloud', name: 'Point Cloud', has_thumbnail: true },
          { type_id: 'legacy', name: 'Legacy', has_thumbnail: false },
        ],
      });
    }

    it('shows a face crop in the image viewer, with zoom and rotate', () => {
      fixture.componentRef.setInput('media', faceMedia);
      TestBed.tick();
      expect(fixture.nativeElement.querySelector('vt-image-viewer')).toBeTruthy();
      expect(fixture.nativeElement.querySelector('vt-document-viewer')).toBeNull();
      expect(toolbar()!.querySelector('[aria-label="Zoom in"]')).toBeTruthy();
      expect(toolbar()!.querySelector('[aria-label="Rotate image left"]')).toBeTruthy();
    });

    it('keeps it there once the registry loads', () => {
      loadRegistry();
      fixture.componentRef.setInput('media', faceMedia);
      TestBed.tick();
      expect(component.viewer).toBe('image');
      expect(fixture.nativeElement.querySelector('vt-image-viewer')).toBeTruthy();
    });

    it('offers no region drawing on a face, whose embedder would drop the box', () => {
      fixture.componentRef.setInput('media', faceMedia);
      (component as unknown as { embedderInfos: WritableSignal<EmbedderInfo[]> }).embedderInfos.set([
        { name: 'face', media_type_id: 'face', supports_patch_regions: false },
      ]);
      TestBed.tick();
      expect(component.regionDrawOffered).toBe(false);
      expect(component.imageViewer()!.regionDraw()).toBe(false);
      // Neither Marquee nor Highlight, and no separator left leading the strip.
      expect(toolbar()!.querySelector('.ivc-btn-toggle')).toBeNull();
      expect(toolbar()!.querySelector('.ivc-sep')).toBeNull();
    });

    it('offers it on a still type whose embedder reads regions', () => {
      fixture.componentRef.setInput('media', faceMedia);
      (component as unknown as { embedderInfos: WritableSignal<EmbedderInfo[]> }).embedderInfos.set([
        { name: 'face', media_type_id: 'face', supports_patch_regions: true },
      ]);
      expect(component.regionDrawOffered).toBe(true);
    });

    it('still offers it on every image, as before', () => {
      fixture.componentRef.setInput('media', { ...mockMedia, media_type: 'image', filename: 'pic.png' });
      TestBed.tick();
      expect(component.regionDrawOffered).toBe(true);
      expect(component.imageViewer()!.regionDraw()).toBe(true);
      expect(toolbar()!.querySelector('[aria-label^="Marquee"]')).toBeTruthy();
    });

    it('goes by the served has_thumbnail, so a new still type needs no edit here', () => {
      loadRegistry();
      fixture.componentRef.setInput('media', { ...mockMedia, media_type: 'point_cloud' });
      TestBed.tick();
      expect(fixture.nativeElement.querySelector('vt-image-viewer')).toBeTruthy();

      fixture.componentRef.setInput('media', { ...mockMedia, media_type: 'legacy' });
      TestBed.tick();
      expect(fixture.nativeElement.querySelector('vt-image-viewer')).toBeNull();
      expect(fixture.nativeElement.querySelector('vt-document-viewer')).toBeTruthy();
    });
  });

  it('should show voting overlay when media is selected', () => {
    fixture.componentRef.setInput('media', mockMedia);
    TestBed.tick();
    expect(fixture.nativeElement.querySelector('vt-voting-overlay')).toBeTruthy();
  });

  it('should display metadata', () => {
    fixture.componentRef.setInput('media', mockMedia);
    component.showMetadata.set(true);
    TestBed.tick();
    const text = fixture.nativeElement.textContent;
    expect(text).toContain('test.wav');
    expect(text).toContain('MD5');
    expect(text).toContain('abc123');
  });

  describe('the Media Type row (#5106)', () => {
    const labels = () =>
      Array.from(fixture.nativeElement.querySelectorAll('.metadata-label') as NodeListOf<HTMLElement>).map((el) =>
        el.textContent?.trim(),
      );

    /** Show the metadata grid for the audio item on a server with `settings`
     *  (the tray's open state is itself a setting, `show_metadata`). The
     *  settings GET is an `rxResource`, so drain a macrotask and tick to issue
     *  it before flushing (see the keyboard canary above). */
    async function showWith(settings: object): Promise<void> {
      fixture.componentRef.setInput('media', mockMedia);
      TestBed.inject(SettingsStateService).load();
      await new Promise<void>((resolve) => setTimeout(resolve));
      TestBed.tick();
      httpMock.expectOne('/api/settings').flush({ show_metadata: true, ...settings });
      await settleZoneless(fixture);
    }

    it('shows on a server open to every type', async () => {
      await showWith({});
      expect(labels()).toContain('Media Type');
    });

    it("drops out on a server locked to the item's type, where it could be nothing else", async () => {
      await showWith({ solo_media_type: 'audio' });
      expect(labels()).not.toContain('Media Type');
      expect(labels()).toContain('MD5');
    });

    it('stays for an item of a type the lock does not account for', async () => {
      await showWith({ solo_media_type: 'image' });
      expect(labels()).toContain('Media Type');
    });
  });

  it('should send vote request on castVote', () => {
    fixture.componentRef.setInput('media', mockMedia);
    component.showAnimations.set(false);
    TestBed.tick();

    let emitted: { id: number; vote: string } | undefined;
    component.mediaVoted.subscribe((e: { id: number; vote: string }) => (emitted = e));

    component.castVote('good');

    // The vote POST sends the absolute target state, not a "vote" click; the
    // server's response reconciles the optimistic local view directly (no
    // follow-up GET /api/votes).
    const voteReq = httpMock.expectOne('/api/medias/1/vote');
    expect(voteBodyWithoutProvenance(voteReq)).toEqual({ target: 'good' });
    voteReq.flush({ state: 'good', click_time: 1 });

    expect(emitted).toEqual({ id: 1, vote: 'good' });
    expect(component.voteState.goodVotes.has(1)).toBe(true);
  });

  /**
   * #5502: Tune's test votes its picks on this same pane, but the votes are the
   * test's: the host sends them, so the pane only swipes and emits, lights the
   * buttons from the host's vote, keeps undo off and draws no region.
   */
  describe('with the votes the host\'s (#5502)', () => {
    beforeEach(() => {
      fixture.componentRef.setInput('media', { ...mockMedia, media_type: 'image' });
      fixture.componentRef.setInput('hostVotes', true);
      component.showAnimations.set(false);
      TestBed.tick();
    });

    it('emits the vote and sends nothing of its own', () => {
      let emitted: { id: number; vote: string } | undefined;
      component.mediaVoted.subscribe((e: { id: number; vote: string }) => (emitted = e));
      component.castVote('bad');
      httpMock.expectNone('/api/medias/1/vote');
      expect(emitted).toEqual({ id: 1, vote: 'bad' });
      expect(component.voteState.badVotes.has(1)).toBe(false);
      expect(component.isVoting()).toBe(false);
    });

    it("lights the host's vote, not the vote state's", () => {
      vi.spyOn(component.voteState, 'effectiveGood').mockReturnValue(true);
      expect(component.isGood).toBe(false);
      fixture.componentRef.setInput('hostVote', 'bad');
      expect(component.isBad).toBe(true);
      expect(component.isGood).toBe(false);
    });

    it('offers no region to draw: a host-owned vote carries none', () => {
      expect(component.regionDrawOffered).toBe(false);
      fixture.componentRef.setInput('hostVotes', false);
      expect(component.regionDrawOffered).toBe(true);
    });
  });

  /**
   * The vote belongs to the item that was selected when the key was pressed.
   * Selection can move while the POST is in flight or during the 180ms swipe
   * animation (a click in the left list, hover-focus, a concurrent auto-advance),
   * so `mediaVoted` must carry the id captured at castVote() time. Emitting the
   * *current* selection's id pairs a new item with the old vote direction, which
   * makes find-view mark the wrong row optimistically verified and makes
   * label-view's auto-advance exclude the wrong id.
   */
  describe('mediaVoted id is pinned to the voted item', () => {
    afterEach(() => {
      vi.useRealTimers();
      document.documentElement.classList.remove(ANIMATIONS_ON_CLASS);
    });

    it('emits the voted id when selection moves while the vote is in flight', () => {
      fixture.componentRef.setInput('media', mockMedia);
      component.showAnimations.set(false);
      TestBed.tick();

      let emitted: { id: number; vote: string } | undefined;
      component.mediaVoted.subscribe((e: { id: number; vote: string }) => (emitted = e));

      component.castVote('good');
      const voteReq = httpMock.expectOne('/api/medias/1/vote');

      // The user clicks a different card before the server answers.
      fixture.componentRef.setInput('media', { ...mockMedia, id: 2, filename: 'other.pdf' });
      TestBed.tick();

      voteReq.flush({ state: 'good', click_time: 1 });

      expect(emitted).toEqual({ id: 1, vote: 'good' });
    });

    it('emits the voted id when selection moves during the swipe animation', async () => {
      vi.useFakeTimers();
      // The settings mirror put `animations-off` on <html> in beforeEach; swap it
      // for `animations-on` so prefersReducedMotion() reports false and castVote()
      // takes the animated (deferred-emit) branch.
      document.documentElement.classList.remove(ANIMATIONS_OFF_CLASS);
      document.documentElement.classList.add(ANIMATIONS_ON_CLASS);

      fixture.componentRef.setInput('media', mockMedia);
      component.showAnimations.set(true);
      TestBed.tick();

      let emitted: { id: number; vote: string } | undefined;
      component.mediaVoted.subscribe((e: { id: number; vote: string }) => (emitted = e));

      component.castVote('bad');
      httpMock.expectOne('/api/medias/1/vote').flush({ state: 'bad', click_time: 1 });
      // The deferred emit has not fired yet; selection moves inside the window.
      expect(emitted).toBeUndefined();

      fixture.componentRef.setInput('media', { ...mockMedia, id: 2, filename: 'other.pdf' });
      TestBed.tick();

      // Drain both the 180ms emit timer and the 300ms spin timer.
      await vi.advanceTimersByTimeAsync(300);
      TestBed.tick();

      expect(emitted).toEqual({ id: 1, vote: 'bad' });
    });
  });

  it('should prevent double voting', () => {
    fixture.componentRef.setInput('media', mockMedia);
    component.showAnimations.set(false);
    TestBed.tick();
    component.isVoting.set(true);
    component.castVote('good');
    httpMock.expectNone('/api/medias/1/vote');
  });

  it('should load votes via voteState', () => {
    component.voteState.loadVotes();
    const req = httpMock.expectOne('/api/votes');
    req.flush({ good: [1, 2], bad: [3], click_times: {}, learned_scores: {} });
    expect(component.voteState.goodVotes.has(1)).toBe(true);
    expect(component.voteState.goodVotes.has(2)).toBe(true);
    expect(component.voteState.badVotes.has(3)).toBe(true);
  });

  it('should clear swipe class when media changes', () => {
    fixture.componentRef.setInput('media', mockMedia);
    TestBed.tick();
    // Simulate swipe ending
    component.swipeClass.set('swipe-right');

    // Change to new media (triggers the media-change effect)
    fixture.componentRef.setInput('media', { ...mockMedia, id: 2, filename: 'next.wav' });
    TestBed.tick();

    expect(component.swipeClass()).toBe('');
  });

  it('should format metadata values', () => {
    expect(component.formatMetadataValue('File Size', 2048)).toBe('2.0 KB');
    expect(component.formatMetadataValue('Duration', 3.5)).toBe('3.5s');
    expect(component.formatMetadataValue('Frequency', 44100)).toBe('44100 Hz');
    expect(component.formatMetadataValue('Other', 'hello')).toBe('hello');
  });

  /**
   * Vote-API contract for region annotations.
   * `region_box` must be present on a yes-vote when a box is drawn, absent on
   * a yes-vote without a box, and never present on any no-vote (no-votes are
   * region-agnostic (see docs/ARCHITECTURE.md → "Embedder binding and routing").
   */
  describe('vote-API contract for region_box', () => {
    const imageMedia: Media = { ...mockMedia, media_type: 'image', filename: 'pic.png' };
    const box: RegionBox = [0.1, 0.2, 0.5, 0.6];

    function setup(): void {
      fixture.componentRef.setInput('media', imageMedia);
      component.showAnimations.set(false);
      TestBed.tick();
    }

    it('attaches region_box to a yes-vote when a box is drawn', () => {
      setup();
      component.onRegionBoxChange(box);
      component.castVote('good');
      const req = httpMock.expectOne('/api/medias/1/vote');
      expect(voteBodyWithoutProvenance(req)).toEqual({ target: 'good', region_box: [0.1, 0.2, 0.5, 0.6] });
      req.flush({ state: 'good', click_time: 1 });
    });

    it('omits region_box from a yes-vote when no box is drawn', () => {
      setup();
      component.castVote('good');
      const req = httpMock.expectOne('/api/medias/1/vote');
      expect(voteBodyWithoutProvenance(req)).toEqual({ target: 'good' });
      req.flush({ state: 'good', click_time: 1 });
    });

    it('omits region_box from a no-vote even when a box is drawn (after confirm)', () => {
      setup();
      component.onRegionBoxChange(box);
      // First ← arms the discard-confirm; no request yet.
      component.castVote('bad');
      httpMock.expectNone('/api/medias/1/vote');
      expect(component.pendingBadConfirm()).toBe(true);
      // Second ← throws the box away and votes no.
      component.castVote('bad');
      const req = httpMock.expectOne('/api/medias/1/vote');
      expect(voteBodyWithoutProvenance(req)).toEqual({ target: 'bad' });
      req.flush({ state: 'bad', click_time: 1 });
    });

    it('omits region_box from a no-vote when no box is drawn (no confirm armed)', () => {
      setup();
      component.castVote('bad');
      const req = httpMock.expectOne('/api/medias/1/vote');
      expect(voteBodyWithoutProvenance(req)).toEqual({ target: 'bad' });
      expect(component.pendingBadConfirm()).toBe(false);
      req.flush({ state: 'bad', click_time: 1 });
    });
  });

  /**
   * Bad-vote-with-box requires two consecutive
   * ← presses (no timer). Esc, mouse-on-box, or item navigation while armed
   * clears the armed state and keeps the box.
   */
  describe('sticky bad-vote-confirm armed state', () => {
    const imageMedia: Media = { ...mockMedia, media_type: 'image', filename: 'pic.png' };
    const box: RegionBox = [0.1, 0.2, 0.5, 0.6];

    function setup(): void {
      fixture.componentRef.setInput('media', imageMedia);
      component.showAnimations.set(false);
      TestBed.tick();
    }

    it('arms on first ← without firing a request, fires on second ←', () => {
      setup();
      component.onRegionBoxChange(box);
      component.castVote('bad');
      httpMock.expectNone('/api/medias/1/vote');
      expect(component.pendingBadConfirm()).toBe(true);
      expect(component.currentRegionBox).toEqual(box);

      component.castVote('bad');
      const req = httpMock.expectOne('/api/medias/1/vote');
      expect(voteBodyWithoutProvenance(req)).toEqual({ target: 'bad' });
      expect(component.pendingBadConfirm()).toBe(false);
      req.flush({ state: 'bad', click_time: 1 });
    });

    it('cancels armed state on onArmedConfirmCanceled (Esc/mouse-on-box) and keeps the box', () => {
      setup();
      component.onRegionBoxChange(box);
      component.castVote('bad');
      expect(component.pendingBadConfirm()).toBe(true);

      // Esc-while-armed (or mousedown-on-box) routes through this handler from
      // the image viewer.
      component.onArmedConfirmCanceled();
      expect(component.pendingBadConfirm()).toBe(false);
      expect(component.currentRegionBox).toEqual(box);
      httpMock.expectNone('/api/medias/1/vote');
    });

    it('cancels armed state when the box is cleared (Esc-while-not-armed routes via regionBoxChange(null))', () => {
      setup();
      component.onRegionBoxChange(box);
      component.castVote('bad');
      expect(component.pendingBadConfirm()).toBe(true);

      component.onRegionBoxChange(null);
      expect(component.pendingBadConfirm()).toBe(false);
      expect(component.currentRegionBox).toBeNull();
    });

    it('cancels armed state when the user navigates to another item', () => {
      setup();
      component.onRegionBoxChange(box);
      component.castVote('bad');
      expect(component.pendingBadConfirm()).toBe(true);

      const next: Media = { ...imageMedia, id: 2, filename: 'next.png' };
      fixture.componentRef.setInput('media', next);
      TestBed.tick();
      expect(component.pendingBadConfirm()).toBe(false);
      expect(component.currentRegionBox).toBeNull();
    });

    it('does not arm when no box is drawn (single ← votes no immediately)', () => {
      setup();
      component.castVote('bad');
      const req = httpMock.expectOne('/api/medias/1/vote');
      expect(voteBodyWithoutProvenance(req)).toEqual({ target: 'bad' });
      expect(component.pendingBadConfirm()).toBe(false);
      req.flush({ state: 'bad', click_time: 1 });
    });

    it('uses the box on a yes-vote even after a first ← would have armed (yes wins over armed-only)', () => {
      setup();
      component.onRegionBoxChange(box);
      // Without arming first: yes-vote attaches the box immediately.
      component.castVote('good');
      const req = httpMock.expectOne('/api/medias/1/vote');
      expect(voteBodyWithoutProvenance(req)).toEqual({ target: 'good', region_box: [0.1, 0.2, 0.5, 0.6] });
      req.flush({ state: 'good', click_time: 1 });
    });
  });

  /**
   * Structural-embedder plan: the matched-region overlay rides patch's
   * `best_region` machinery, so the Highlight toggle must show for *both*
   * patch-region and structural (geometric-verification) embedders — structural
   * embedders emit the RANSAC inlier box as `best_region` but leave
   * `supports_patch_regions` false. The marquee copy also nudges toward boxing
   * the pattern on structural datasets (the box defines the template).
   */
  describe('region-overlay capability + structural marquee copy', () => {
    const imageMedia: Media = { ...mockMedia, media_type: 'image', filename: 'pic.png', embedder: 'enc' };

    function withEmbedders(infos: EmbedderInfo[]): void {
      (component as unknown as { embedderInfos: WritableSignal<EmbedderInfo[]> }).embedderInfos.set(infos);
    }

    function info(over: Partial<EmbedderInfo>): EmbedderInfo {
      return { name: 'enc', media_type_id: 'image', ...over };
    }

    it('hides the overlay toggle when the embedder is single-vector (neither capability)', () => {
      fixture.componentRef.setInput('media', imageMedia);
      withEmbedders([info({})]);
      expect(component.regionOverlayCapable).toBe(false);
    });

    it('shows the overlay toggle for patch-region embedders', () => {
      fixture.componentRef.setInput('media', imageMedia);
      withEmbedders([info({ supports_patch_regions: true })]);
      expect(component.regionOverlayCapable).toBe(true);
    });

    it('shows the overlay toggle for structural embedders (geometric verification)', () => {
      fixture.componentRef.setInput('media', imageMedia);
      withEmbedders([info({ supports_geometric_verification: true })]);
      expect(component.regionOverlayCapable).toBe(true);
    });

    it('defaults to no overlay when the embedder is unknown / not yet loaded', () => {
      fixture.componentRef.setInput('media', imageMedia);
      withEmbedders([]);
      expect(component.regionOverlayCapable).toBe(false);
    });

    it('nudges marquee copy toward boxing the pattern on structural datasets', () => {
      fixture.componentRef.setInput('media', imageMedia);
      withEmbedders([info({ supports_geometric_verification: true })]);
      expect(component.structuralDataset).toBe(true);
      expect(component.marqueeTitle).toContain('box the pattern you want to match');
      expect(component.marqueeAriaLabel).toBe('Marquee: box the pattern to match');
    });

    it('keeps generic marquee copy on non-structural datasets', () => {
      fixture.componentRef.setInput('media', imageMedia);
      withEmbedders([info({ supports_patch_regions: true })]);
      expect(component.structuralDataset).toBe(false);
      expect(component.marqueeTitle).toContain('draw a region');
      expect(component.marqueeAriaLabel).toBe('Marquee: draw region');
    });
  });

  // The panel owns the vertical band below the image (toolbar, vote row,
  // metadata tray), so it is the only place a mousedown there can be caught and
  // handed to the viewer. It stays a pure delegation: the viewer decides whether
  // to claim the event.
  describe('off-canvas region-draw delegation', () => {
    const imageMedia: Media = { ...mockMedia, media_type: 'image', filename: 'pic.png' };

    function stubViewer(): { calls: MouseEvent[] } {
      const calls: MouseEvent[] = [];
      (component as unknown as { imageViewer: () => unknown }).imageViewer = () => ({
        tryStartOffCanvasDraw: (e: MouseEvent) => calls.push(e),
        regionDrawActive: true,
      });
      return { calls };
    }

    function mousedown(): MouseEvent {
      return { button: 0, clientX: 10, clientY: 10, target: document.createElement('div') } as unknown as MouseEvent;
    }

    it('forwards a panel mousedown to the image viewer', () => {
      fixture.componentRef.setInput('media', imageMedia);
      const { calls } = stubViewer();
      component.onPanelMouseDown(mousedown());
      expect(calls.length).toBe(1);
    });

    it('does not forward for non-image media', () => {
      fixture.componentRef.setInput('media', { ...mockMedia, media_type: 'audio' });
      const { calls } = stubViewer();
      component.onPanelMouseDown(mousedown());
      expect(calls.length).toBe(0);
    });

    it('reports regionDrawActive only for images, for the panel-wide crosshair', () => {
      fixture.componentRef.setInput('media', imageMedia);
      stubViewer();
      expect(component.regionDrawActive).toBe(true);
      fixture.componentRef.setInput('media', { ...mockMedia, media_type: 'audio' });
      expect(component.regionDrawActive).toBe(false);
    });

    it('is inert when there is no image viewer mounted', () => {
      fixture.componentRef.setInput('media', imageMedia);
      (component as unknown as { imageViewer: () => unknown }).imageViewer = () => undefined;
      expect(component.regionDrawActive).toBe(false);
      expect(() => component.onPanelMouseDown(mousedown())).not.toThrow();
    });
  });

  /**
   * The vote-swipe animation ends `forwards`, so the outgoing node stays
   * parked off-screen until the class that put it there is cleared — and the
   * only thing that clears it is the media-change effect. A host with nowhere
   * to advance never produces that change, so mid-dataset votes left the pane
   * blank with the item still selected (#4028).
   */
  describe('the swipe un-pins itself when nothing replaces the item (#4028)', () => {
    const docMedia: Media = { ...mockMedia, media_type: 'document' };

    afterEach(() => {
      document.documentElement.classList.remove(ANIMATIONS_ON_CLASS);
      document.documentElement.classList.add(ANIMATIONS_OFF_CLASS);
    });

    it('clears the swipe class once the vote has been handed to the host', async () => {
      // jsdom reports `prefers-reduced-motion: reduce`, which would take the
      // un-animated branch; opt in the way the id-pinning specs above do.
      document.documentElement.classList.remove(ANIMATIONS_OFF_CLASS);
      document.documentElement.classList.add(ANIMATIONS_ON_CLASS);
      fixture.componentRef.setInput('media', docMedia);
      component.showAnimations.set(true);
      TestBed.tick();

      component.castVote('good');
      httpMock.expectOne('/api/medias/1/vote').flush({ state: 'good', click_time: 1 });
      TestBed.tick();
      // Mid-animation the node is deliberately off-screen.
      expect(component.swipeClass()).toBe('swipe-right');

      // The host is free not to advance, and with no ranking loaded it never
      // does — the media input stays on the item just voted on.
      await new Promise<void>((resolve) => setTimeout(resolve, 250));
      TestBed.tick();

      expect(component.swipeClass()).toBe('');
      const wrapper = fixture.nativeElement.querySelector('.media-swipe-wrapper') as HTMLElement;
      expect(wrapper).toBeTruthy();
      expect(wrapper.className).not.toContain('swipe-right');
      expect(wrapper.className).not.toContain('swipe-left');
    });
  });

  /**
   * When the host's advance is a server round-trip (Train's `new` Select mode),
   * the item just voted on has to stay swiped off-screen until its successor
   * arrives. Un-pinning at the end of the swipe, as #4028's fix did for every
   * vote, brought it back for the length of the wait: the voted image
   * flickered on screen before the next one replaced it (#4307).
   */
  describe('the swipe stays parked while the host fetches the next item (#4307)', () => {
    const docMedia: Media = { ...mockMedia, media_type: 'document' };

    beforeEach(() => {
      document.documentElement.classList.remove(ANIMATIONS_OFF_CLASS);
      document.documentElement.classList.add(ANIMATIONS_ON_CLASS);
      fixture.componentRef.setInput('media', docMedia);
      component.showAnimations.set(true);
      TestBed.tick();
      // Stand in for Train in `new` mode: the vote handler starts a round-trip
      // for the next item, and the host says so through the input.
      component.mediaVoted.subscribe(() => fixture.componentRef.setInput('advancePending', true));
    });

    afterEach(() => {
      document.documentElement.classList.remove(ANIMATIONS_ON_CLASS);
      document.documentElement.classList.add(ANIMATIONS_OFF_CLASS);
    });

    /** Vote, and wait out the 180ms swipe that hands the vote to the host. */
    async function voteAndSwipe(): Promise<void> {
      component.castVote('bad');
      httpMock.expectOne('/api/medias/1/vote').flush({ state: 'bad', click_time: 1 });
      TestBed.tick();
      await new Promise<void>((resolve) => setTimeout(resolve, 250));
      TestBed.tick();
    }

    const wrapperClass = (): string =>
      (fixture.nativeElement.querySelector('.media-swipe-wrapper') as HTMLElement).className;

    it('keeps the voted item off-screen until the next one arrives', async () => {
      await voteAndSwipe();
      expect(component.swipeClass()).toBe('swipe-left');
      expect(wrapperClass()).toContain('swipe-left');

      // The answer lands: the host selects the next item and stops waiting,
      // in the same turn.
      fixture.componentRef.setInput('media', { ...docMedia, id: 2, filename: 'next.pdf' });
      fixture.componentRef.setInput('advancePending', false);
      TestBed.tick();

      expect(component.swipeClass()).toBe('');
      expect(wrapperClass()).not.toContain('swipe-left');
    });

    it('brings the voted item back when the wait ends with nothing to show', async () => {
      await voteAndSwipe();
      expect(component.swipeClass()).toBe('swipe-left');

      // The round-trip failed or was superseded: no next item, and no longer
      // waiting for one. #4028's rule applies again.
      fixture.componentRef.setInput('advancePending', false);
      TestBed.tick();

      expect(component.swipeClass()).toBe('');
      expect(wrapperClass()).not.toContain('swipe-left');
    });
  });

  /**
   * The other empty pane: nothing is selected at all. It used to be one line of
   * grey text in an otherwise black rectangle, which reads as a broken view
   * rather than as a state — and it says "select a media item" without saying
   * where from (#4028).
   */
  describe('nothing-selected placeholder (#4028)', () => {
    it('names where to pick one from, and takes the host\'s wording', () => {
      TestBed.tick();
      const pane = fixture.nativeElement.querySelector('.placeholder-pane');
      expect(pane).toBeTruthy();
      expect(pane.querySelector('.placeholder-text').textContent).toContain('Select a media item');
      expect(pane.querySelector('.placeholder-hint').textContent).toContain('on the left');

      fixture.componentRef.setInput('placeholderHint', 'Score the dataset to build a queue.');
      TestBed.tick();
      expect(fixture.nativeElement.querySelector('.placeholder-hint').textContent)
        .toContain('Score the dataset to build a queue.');
    });

    it('yields to the exhausted pane, which is a different fact', () => {
      fixture.componentRef.setInput('exhausted', true);
      TestBed.tick();

      expect(fixture.nativeElement.querySelector('.placeholder-pane')).toBeNull();
      expect(fixture.nativeElement.querySelector('.exhausted-pane')).toBeTruthy();
    });
  });

  /**
   * #3887: voting on the last unlabeled item left this pane blank. The swipe
   * animation pins the outgoing media node off-screen with `forwards` until a
   * new item replaces it; the host has nothing to advance to, and `media()` is
   * still the item just voted on — so the "Select a media item" empty state
   * never fires either. `exhausted` is that state's name.
   */
  describe('exhausted queue (#3887)', () => {
    // Document media keeps the viewer inert in jsdom (no fetch, no HTTP), so
    // the afterEach `httpMock.verify()` has nothing incidental to trip on.
    const docMedia: Media = { ...mockMedia, media_type: 'document' };

    function exhaust(): void {
      fixture.componentRef.setInput('media', docMedia);
      fixture.componentRef.setInput('exhausted', true);
      TestBed.tick();
    }

    it('replaces the viewer with a message instead of leaving the pane blank', () => {
      fixture.componentRef.setInput('media', docMedia);
      TestBed.tick();
      expect(fixture.nativeElement.querySelector('.exhausted-pane')).toBeNull();

      fixture.componentRef.setInput('exhausted', true);
      TestBed.tick();

      const pane = fixture.nativeElement.querySelector('.exhausted-pane');
      expect(pane).toBeTruthy();
      expect(pane.querySelector('.exhausted-heading').textContent).toContain('Nothing left to label');
      expect(pane.querySelector('.exhausted-body').textContent.trim().length).toBeGreaterThan(0);
      // The viewer — and the swipe wrapper that strands it off-screen — is gone.
      expect(fixture.nativeElement.querySelector('.media-swipe-wrapper')).toBeNull();
      expect(fixture.nativeElement.querySelector('vt-document-viewer')).toBeNull();
      // Not the generic "nothing selected" placeholder: an item IS still selected.
      expect(fixture.nativeElement.querySelector('.placeholder-text')).toBeNull();
    });

    it('takes the heading and detail the host supplies', () => {
      fixture.componentRef.setInput('exhaustedHeading', 'All items reviewed');
      fixture.componentRef.setInput('exhaustedDetail', 'Check Stats or export.');
      exhaust();

      expect(fixture.nativeElement.querySelector('.exhausted-heading').textContent)
        .toContain('All items reviewed');
      expect(fixture.nativeElement.querySelector('.exhausted-body').textContent)
        .toContain('Check Stats or export.');
    });

    /**
     * Picking another dataset or detector is the likely next move once a
     * detector is finished, and both live on the Dashboard — so the pane that
     * announces the end offers the way there rather than leaving the user to
     * find the top bar.
     */
    it('offers the way out to the Dashboard, and takes it', async () => {
      const router = TestBed.inject(Router);
      const navigate = vi.spyOn(router, 'navigate').mockResolvedValue(true);
      exhaust();

      const action = fixture.nativeElement.querySelector(
        '.exhausted-pane .empty-state__action',
      ) as HTMLButtonElement;
      expect(action).toBeTruthy();
      expect(action.textContent).toContain('Return to Dashboard');
      expect(action.disabled).toBe(false);

      action.click();
      await settleZoneless(fixture);

      expect(navigate).toHaveBeenCalledWith(['/dashboard']);
    });

    /**
     * Autopilot's stop at Done (#5774): the detector is trained, so the
     * Dashboard is the primary way on, and Manual the way to label more.
     */
    it("leads with the Dashboard on Autopilot's Done stop, and offers Manual when asked", async () => {
      const router = TestBed.inject(Router);
      const navigate = vi.spyOn(router, 'navigate').mockResolvedValue(true);
      fixture.componentRef.setInput('trainedStop', true);
      exhaust();
      const buttons = () =>
        Array.from(fixture.nativeElement.querySelectorAll('.exhausted-pane button')) as HTMLButtonElement[];
      expect(buttons().map((b) => b.textContent!.trim())).toEqual(['Go to Dashboard']);
      expect(buttons()[0].classList).toContain('btn--primary');

      fixture.componentRef.setInput('manualOffered', true);
      TestBed.tick();
      expect(buttons().map((b) => b.textContent!.trim())).toEqual(['Go to Dashboard', 'Keep labeling in Manual']);
      const manual = vi.fn();
      component.manualRequested.subscribe(manual);
      buttons()[1].click();
      await settleZoneless(fixture);
      expect(manual).toHaveBeenCalledTimes(1);
      expect(navigate).not.toHaveBeenCalled();

      buttons()[0].click();
      await settleZoneless(fixture);
      expect(navigate).toHaveBeenCalledWith(['/dashboard']);
    });

    it('keeps the way out to itself — the placeholder is not a dead end', () => {
      // Nothing selected is a "pick one" state, not a finished one: the grid
      // beside the pane is full of items, so an exit button there would compete
      // with the thing the user should actually click.
      TestBed.tick();
      expect(fixture.nativeElement.querySelector('.placeholder-pane .empty-state__action'))
        .toBeNull();
    });

    it('renders both vote buttons disabled and unhighlighted', () => {
      // A landed vote would otherwise keep its button lit — the stale highlight
      // the blank pane used to be left showing.
      component.voteState.applyOptimisticState(docMedia.id, 'good');
      exhaust();

      const overlay = fixture.nativeElement.querySelector('vt-voting-overlay');
      expect(overlay).toBeTruthy();
      const good = overlay.querySelector('.btn-good') as HTMLButtonElement;
      const bad = overlay.querySelector('.btn-bad') as HTMLButtonElement;
      expect(good.disabled).toBe(true);
      expect(bad.disabled).toBe(true);
      expect(good.classList.contains('voted')).toBe(false);
      expect(bad.classList.contains('voted')).toBe(false);
    });

    it('refuses a vote, so none is cast against the item that is no longer shown', () => {
      exhaust();

      component.castVote('good');

      // `httpMock.verify()` in afterEach would also catch a stray POST; assert
      // it directly so a regression names this case.
      expect(httpMock.match('/api/medias/1/vote').length).toBe(0);
    });
  });
});
