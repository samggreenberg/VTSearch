import { ChangeDetectionStrategy, Component, computed, DestroyRef, effect, inject, input, OnDestroy, output, signal, viewChild } from '@angular/core';
import { KeyValuePipe, NgTemplateOutlet, TitleCasePipe } from '@angular/common';
import { Router } from '@angular/router';
import { rxResource, takeUntilDestroyed, toObservable, toSignal } from '@angular/core/rxjs-interop';
import { switchMap } from 'rxjs';
import { EmbedderInfo, Media, PayloadVariant } from '../../models/api.models';
import { MediasApiService } from '../../services/medias-api.service';
import { KeyboardService, NavDirection } from '../../services/keyboard.service';
import { VoteStateService } from '../../services/vote-state.service';
import { SettingsStateService } from '../../services/settings-state.service';
import { SortStateService } from '../../services/sort-state.service';
import { DatasetsListingsApiService } from '../../services/datasets-listings-api.service';
import { ActiveDatasetService } from '../../services/active-dataset.service';
import { ActiveDetectorService } from '../../services/active-detector.service';
import { SourcePhotoService, WiderView, widerView } from '../../services/source-photo.service';
import { FaceReferenceService } from '../../services/face-reference.service';
import { FaceEvenOutService, MeasureRequest, measureKey } from '../../services/face-even-out.service';
import { ActiveContextService } from '../../services/active-context.service';
import { ToneMap, greyPair, toneMap } from './face-even-out/even-out';
import { MediaTypeCapabilityService } from '../../services/media-type-capability.service';
import { SourcePhotoModalComponent } from '../modals/source-photo-modal/source-photo-modal.component';
import { AudioPlayerComponent } from './audio-player/audio-player.component';
import { ImageViewerComponent, RegionBox } from './image-viewer/image-viewer.component';
import { ViewLink } from './image-viewer/face-link';
import { ImageViewControlsComponent } from './image-view-controls/image-view-controls.component';
import { FaceChecklistComponent } from './face-checklist/face-checklist.component';
import { FaceReferenceComponent } from './face-reference/face-reference.component';
import { VideoPlayerComponent } from './video-player/video-player.component';
import { BlurToggleComponent } from './blur-toggle/blur-toggle.component';
import { TextViewerComponent } from './text-viewer/text-viewer.component';
import { DocumentViewerComponent } from './document-viewer/document-viewer.component';
import { VoteHintId, VotingOverlayComponent } from './voting-overlay/voting-overlay.component';
import { StrayLabel, StrayLabelComponent, StrayLabelVote } from './stray-label/stray-label.component';
import { CopyDetailButtonComponent } from '../copy-detail-button/copy-detail-button.component';
import { IconComponent } from '../icon/icon.component';
import { prefersReducedMotion } from '../../utils/reduced-motion';
import { formatMetadataValue as formatMetadataValueUtil } from '../../utils/format-metadata';
import { isSoloMediaType } from '../../utils/solo-media-type';

/** The viewers the pane can show an item in. */
export type CenterViewer = 'audio' | 'image' | 'video' | 'text' | 'document';

/** The media types with a viewer of their own, named after the type. */
const OWN_VIEWER_TYPES: ReadonlySet<string> = new Set<CenterViewer>(['audio', 'image', 'video', 'text', 'document']);

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-center-panel',
  standalone: true,
  imports: [
    KeyValuePipe,
    NgTemplateOutlet,
    TitleCasePipe,
    AudioPlayerComponent,
    ImageViewerComponent,
    ImageViewControlsComponent,
    FaceReferenceComponent,
    FaceChecklistComponent,
    VideoPlayerComponent,
    BlurToggleComponent,
    TextViewerComponent,
    DocumentViewerComponent,
    VotingOverlayComponent,
    StrayLabelComponent,
    CopyDetailButtonComponent,
    IconComponent,
    SourcePhotoModalComponent,
  ],
  templateUrl: './center-panel.component.html',
  styleUrl: './center-panel.component.scss',
})
export class CenterPanelComponent implements OnDestroy {
  private mediasApi = inject(MediasApiService);
  private keyboard = inject(KeyboardService);
  voteState = inject(VoteStateService);
  private settingsState = inject(SettingsStateService);
  private sortState = inject(SortStateService);
  private datasetsListingsApi = inject(DatasetsListingsApiService);
  private router = inject(Router);
  private destroyRef = inject(DestroyRef);
  private activeDataset = inject(ActiveDatasetService);
  private activeDetector = inject(ActiveDetectorService);
  private mediaTypeCaps = inject(MediaTypeCapabilityService);
  private faceRefs = inject(FaceReferenceService);
  private evenOut = inject(FaceEvenOutService);
  private activeContext = inject(ActiveContextService);
  readonly sourcePhoto = inject(SourcePhotoService);

  readonly media = input<Media | null>(null);
  readonly disabled = input(false);

  /**
   * A stored label whose item is not in the loaded dataset, picked from the
   * Good / Bad pile (#5769). While set, the pane shows it in place of
   * {@link media} (which stays selected underneath, so dropping it returns
   * there): its thumbnail, since there are no bytes to view, a line saying
   * why, and a live vote row whose votes go to {@link strayLabelVoted}. Ahead
   * of {@link exhausted}: picking a label is the user asking to see it.
   */
  readonly strayLabel = input<StrayLabel | null>(null);

  /**
   * The host has nothing left to show: every item its queue knows about is
   * labeled (Train) or verified (Find).
   *
   * Distinct from {@link disabled}, which means "voting is momentarily blocked"
   * and also gates undo/redo. Undo is the *exit* from an exhausted queue — it
   * makes an item unlabeled again — so it must keep working here.
   *
   * Distinct from a null {@link media} too: the item just voted on is still
   * selected, so the viewer's own empty state does not fire. Left to itself the
   * pane renders blank, because the vote-swipe animation pins the outgoing node
   * off-screen with `forwards` until a new item replaces it and nothing ever
   * does (#3887).
   */
  readonly exhausted = input(false);
  readonly exhaustedHeading = input('Nothing left to label');
  readonly exhaustedDetail = input(
    'Every item in the current ranking has been labeled. Load more results, ' +
      'change the sort, or export your labels.',
  );
  /**
   * The {@link exhausted} pane is Autopilot's stop at Done (#5774), not a queue
   * run dry: the detector is trained, so the Dashboard, where it is put to work,
   * is the primary way on.
   */
  readonly trainedStop = input(false);
  /**
   * Offer "Keep labeling in Manual" on the {@link exhausted} pane, which emits
   * {@link manualRequested}. Train's Done stop only, and not under the
   * Autopilot-only lock, which has no Manual tab.
   */
  readonly manualOffered = input(false);
  /**
   * The line under "Select a media item to view". The host knows what the list
   * beside the pane actually is — a ranking to label, or a work queue to verify
   * — so it names the way out rather than leaving the pane to imply one (#4028).
   */
  readonly placeholderHint = input(
    'Pick one from the list on the left, or run a sort to rank them.',
  );
  /**
   * The host has asked for the item after the one just voted on and is still
   * waiting for it — Train's `new` Select mode, whose pick is a server
   * round-trip. While this is true the vote-swipe stays parked off-screen;
   * see {@link swipeParked}. Hosts whose advance is synchronous leave it false.
   */
  readonly advancePending = input(false);
  /**
   * Which of Toasty's hints stands over the Good / Bad buttons (#4680, #4807),
   * if any. The host decides: Train asks for a first vote while Autopilot runs
   * on a detector with no labels yet, then says what each phase is after.
   */
  readonly voteHint = input<VoteHintId | null>(null);
  /**
   * The host owns the votes cast here (#5502): Tune's test of the line, whose
   * picks are voted through `/api/line-test` rather than the ordinary vote
   * state, but on this same pane, so they look and feel like every other
   * vote. A vote is only emitted ({@link mediaVoted}), after the same swipe;
   * the buttons light from {@link hostVote}; undo and redo, which walk the
   * ordinary vote history, are off (↓ walks back instead, through the host);
   * and no region is drawn, since such a vote carries none.
   */
  readonly hostVotes = input(false);
  /**
   * The active detector is a received, read-only copy (Train only): the
   * Good / Bad buttons are disabled with a line saying so and a Fork, and the
   * vote keys, undo and redo do nothing, since each would change its labels.
   * Navigation still works. The server's 409 `detector_read_only` stays the
   * backstop (`errorInterceptor`).
   */
  readonly readOnly = input(false);
  /** The host's vote on the item on screen, under {@link hostVotes}. */
  readonly hostVote = input<'good' | 'bad' | null>(null);
  readonly mediaVoted = output<{
    id: number;
    vote: 'good' | 'bad';
}>();

  /**
   * Down / Up: walk back to an item already voted on, or return to the queue
   * (#4032).  Emitted rather than handled here because "the next unlabeled
   * item" is the host's rule, not the pane's — Train advances down the
   * ranking, Find walks outward from the cutoff — and the host also owns the
   * selection the walk moves.
   */
  readonly navigateRequested = output<NavDirection>();

  /** The read-only line's Fork (see {@link readOnly}); the host makes the copy. */
  readonly forkRequested = output<void>();

  /** "Keep labeling in Manual" on the Done stop (see {@link manualOffered}); the host switches tabs. */
  readonly manualRequested = output<void>();

  /** A vote on the {@link strayLabel}: the host sends it to the labelset by element id. */
  readonly strayLabelVoted = output<StrayLabelVote>();

  readonly strayView = viewChild(StrayLabelComponent);
  readonly audioPlayer = viewChild(AudioPlayerComponent);
  readonly imageViewer = viewChild(ImageViewerComponent);
  readonly videoPlayer = viewChild(VideoPlayerComponent);
  /** The compare layout's reference pane, while it is on screen. Its own
   *  viewer lives in its template, so {@link imageViewer} stays the candidate's. */
  readonly faceReference = viewChild(FaceReferenceComponent);
  /**
   * Ties the reference's viewer to the candidate's in the compare layout
   * (#5647): the reference is sized and placed to match the candidate's face,
   * and zooms and pans with it. The candidate leads, so its view is what the
   * keys and its toolbar have always moved. Only while both faces have
   * landmarks and are shown as crops; under Wider the photos are not levelled,
   * so the points measured on the levelled crops do not land on them.
   */
  readonly faceLink = new ViewLink();

  // These fields are written from non-bound callbacks — the keyboard-shortcut
  // dispatch (`KeyboardService.action$`), HTTP/vote subscriptions, and timers —
  // and read in the template, so under zoneless CD they must be signals: a plain
  // field write from those callbacks would not notify the scheduler and the view
  // would silently go stale. (zoneless-migration.md, Phase 1.2 / Recipe B & F.)
  readonly isVoting = signal(false);
  readonly volume = signal(1);
  readonly audioPlaying = signal(true);
  readonly showAnimations = signal(true);
  readonly showMetadata = signal(false);
  /** The user's Compare choice (the `face_compare` setting): on until they
   *  turn it off. Whether it shows is {@link compareOn}. */
  readonly faceCompare = signal(true);
  readonly swipeClass = signal('');
  readonly spinningVote = signal<'good' | 'bad' | null>(null);

  /**
   * The swipe has finished and the vote has been handed to the host, but the
   * item it flung off-screen is still the one selected. The un-pin effect in
   * the constructor clears the swipe from here once the host is not waiting on
   * a next item ({@link advancePending}).
   */
  private readonly swipeParked = signal(false);

  /** Transient text shown after Cmd/Ctrl-Z; auto-cleared after a short delay. */
  readonly undoToastText = signal<string | null>(null);
  private undoToastTimer: ReturnType<typeof setTimeout> | null = null;

  // Bad-vote-with-box state: drawing a box is real work, so a stray ← shouldn't
  // throw it away. The first ← arms a sticky discard-confirm state (no timeout);
  // the second ← throws the box away and votes no. Esc, a mousedown on the box,
  // a Shift-drag-redraw, or navigating to another item all clear the armed
  // state without voting and without discarding the box.
  // Public so the template can bind it into the image viewer.
  currentRegionBox: RegionBox | null = null;
  readonly pendingBadConfirm = signal(false);

  /** Which payload the viewer shows for an item a MediaCleaner rewrote at load
   *  time (``docs/plans/media-cleaners.md``): the canonical cleaned bytes, or
   *  the pre-clean snapshot.  Always back to Clean on a media change - the
   *  cleaned payload is the one the detector actually scored, so it is what the
   *  user should see by default on every new item. */
  readonly payloadVariant = signal<PayloadVariant>('');

  /** Embedder capability listings, loaded once in init(). Used to decide
   *  whether the active dataset's embedder emits a best-match region overlay
   *  (patch-region or structural), which gates the Highlight toggle, and
   *  whether it is structural, which tunes the marquee copy. A signal: the
   *  listing lands from an HTTP callback, after the template may already have
   *  read the getters built on it. */
  private readonly embedderInfos = signal<EmbedderInfo[]>([]);

  private spinTimer: ReturnType<typeof setTimeout> | null = null;

  private _pausedByVisibility = false;

  /**
   * The focused item to ask Show in photo about (#4750), or undefined when the
   * active dataset's import produced no Image dataset to find a photo in.
   * Keyed on the dataset too, since media ids are per dataset; compared by
   * value so a metadata hydration of the same item asks nothing new.
   */
  private readonly sourceKey = computed(
    () => {
      const media = this.media();
      if (!media || !this.sourcePhoto.offered()) return undefined;
      return { datasetId: this.activeDataset.activeId(), mediaId: media.id };
    },
    { equal: (a, b) => a?.datasetId === b?.datasetId && a?.mediaId === b?.mediaId },
  );

  private readonly sourceLookup = rxResource({
    params: () => this.sourceKey(),
    stream: ({ params }) => this.sourcePhoto.lookup(params.mediaId),
  });

  /**
   * Offer Show in photo on the focused item: its dataset has a photo sibling,
   * and the item's own lookup has not come back saying it has no source. An
   * unloaded sibling (409) still offers it; the overlay offers the load.
   */
  readonly showInPhotoOffered = computed(() => {
    if (!this.sourceKey()) return false;
    const kind = this.sourceLookup.value()?.kind;
    return kind !== 'none' && kind !== 'error';
  });

  /**
   * Offer the compare layout's Wider toggle (#5645): the layout is on and the
   * Image dataset with the photos is loaded. A lookup answering 409 overrules
   * a registry that has not heard of an unload yet. Not per face: a face whose
   * own photo cannot be found keeps the toggle and stays on its crop.
   */
  readonly widerOffered = computed(
    () => this.compareOn && this.sourcePhoto.photosLoaded() && this.sourceLookup.value()?.kind !== 'not-loaded',
  );

  /** The user's Wider choice, which holds for the page's lifetime. */
  readonly wider = this.faceRefs.wider;

  /** Both faces are shown from their photos: offered, and turned on. */
  readonly widerOn = computed(() => this.widerOffered() && this.wider());

  /**
   * What the candidate's viewer shows (see {@link WiderView}): the crop, or
   * under Wider its photo framed wide on it, out of the same lookup Show in
   * photo asks.
   */
  readonly candidateView = computed<WiderView>(() => {
    if (!this.widerOn()) return { kind: 'crop' };
    return widerView(this.sourceLookup.value(), this.sourceLookup.isLoading(), this.media()?.filename);
  });

  /**
   * The candidate's crop to measure for evening out (#5674, #5675), while the
   * compare layout is on: its own picture, in the payload on screen, whatever
   * Wider shows, since the map is global. Its landmarks were measured on the
   * clean crop, so the original payload is measured without them.
   */
  private readonly candidateMeasureRequest = computed<MeasureRequest | undefined>(
    () => {
      const media = this.media();
      if (!media || !this.compareOn || this.viewer !== 'image') return undefined;
      // Media ids, and so the URL's meaning, are per dataset.
      this.activeDataset.activeId();
      const variant = this.payloadVariant();
      return {
        src: this.activeContext.mediaUrl(`/api/medias/${media.id}/image`, { variant }),
        landmarks: variant === '' ? media.face_landmarks : null,
      };
    },
    { equal: (a, b) => (a && b ? measureKey(a) === measureKey(b) : a === b) },
  );

  private readonly candidateMeasure = toSignal(
    toObservable(this.candidateMeasureRequest).pipe(switchMap((request) => this.evenOut.measured(request))),
    { initialValue: null },
  );

  /** The panes are evened out: the compare layout is on, and the originals key is not held. */
  readonly evenOutShown = computed(() => this.compareOn && !this.evenOut.showOriginals());

  /** Both panes in greyscale (#5674): the pair rule, over both faces' pictures. */
  readonly paneGreyscale = computed(() => {
    if (!this.evenOutShown()) return false;
    const candidate = this.candidateMeasure()?.grey ?? null;
    const reference = this.faceReference()?.measure()?.grey ?? null;
    return greyPair(candidate, reference, this.evenOut.choices());
  });

  /** The candidate's exposure, contrast and white-balance map (#5675), or null for none. */
  readonly candidateToneMap = computed<ToneMap | null>(() => {
    const measure = this.candidateMeasure();
    return this.evenOutShown() && measure ? toneMap(measure, this.evenOut.choices()) : null;
  });

  constructor() {
    effect(() => {
      const settings = this.settingsState.settingsSignal();
      if (!settings) return;
      this.volume.set(settings.volume ?? 1);
      this.audioPlaying.set(settings.audio_playing !== false);
      this.showAnimations.set(settings.show_animations !== 'hide');
      this.showMetadata.set(settings.show_metadata === true);
      this.faceCompare.set(settings.face_compare !== false);
    });

    // Reset per-item transient state on every media change (including same-id
    // reference changes from metadata-cache hydration, matching the old
    // ngOnChanges behavior).
    effect(() => {
      this.media();
      this.swipeClass.set('');
      this.swipeParked.set(false);
      // Navigating to another item clears the armed bad-vote-confirm state.
      // ImageViewer also clears its own regionBox on media change and will emit null;
      // resetting eagerly here keeps state coherent across the swap.
      this.pendingBadConfirm.set(false);
      this.currentRegionBox = null;
      // Back to the canonical payload: "show me the original" is a per-item
      // question, and leaving it latched would silently show the next item's
      // pre-clean bytes (or nothing, for an item with no snapshot).
      this.payloadVariant.set('');
    });

    // Un-pin a parked swipe once no next item is on its way. The animation
    // ends `forwards`, so the node stays off-screen until something clears the
    // class. When the host advances, the media-change effect above does, in
    // the same tick the new item arrives. When the host has nowhere to advance
    // (no ranking loaded, so every vote takes the pick rule's `none` branch)
    // that change never comes, and the pane would go blank mid-dataset with the
    // item still selected (#4028) — so the item slides back into view with its
    // vote registered, which is what the animations-off path has always done.
    //
    // Not while the host is still fetching the next item, though: un-pinning
    // then brings the voted item back for the whole round-trip, and it flickers
    // on screen before its successor replaces it (#4307).
    effect(() => {
      if (!this.swipeParked() || this.advancePending()) return;
      this.swipeClass.set('');
      this.swipeParked.set(false);
    });
  }

  ngOnDestroy(): void {
    // The overlay is rendered here; leaving the view must not leave it armed
    // to reopen over the next one.
    this.sourcePhoto.close();
    this.stopPlayback();
    this.keyboard.stop();
    this.evenOut.showOriginals.set(false);
    if (this.spinTimer) clearTimeout(this.spinTimer);
    if (this.undoToastTimer) clearTimeout(this.undoToastTimer);
    document.removeEventListener('visibilitychange', this.onVisibilityChange);
  }

  /** Open the focused item's source photo (Show in photo, #4750). */
  openSourcePhoto(): void {
    const media = this.media();
    if (media) this.sourcePhoto.open(media.id);
  }

  /** Stop all media playback (used on navigation away). */
  stopPlayback(): void {
    const audio = this.audioPlayer()?.audioRef()?.nativeElement;
    if (audio) {
      audio.pause();
    }
    const video = this.videoPlayer()?.videoRef()?.nativeElement;
    if (video) {
      video.pause();
    }
  }

  /** Initialize: load settings, start keyboard listener, listen for tab visibility. */
  init(): void {
    this.loadSettings();
    this.keyboard.start();
    // Show in photo is offered on convert-in datasets only, which the
    // media-type registry names (`SourcePhotoService.offered`).
    this.mediaTypeCaps.ensureLoaded();
    this.datasetsListingsApi
      .getEmbedders()
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (embedders) => this.embedderInfos.set(embedders),
      });
    document.addEventListener('visibilitychange', this.onVisibilityChange);
    this.keyboard.action$.pipe(takeUntilDestroyed(this.destroyRef)).subscribe((action) => {
      switch (action.type) {
        case 'vote':
          if (!action.direction || this.disabled() || this.readOnly()) break;
          // The stray label on screen takes the keys, as its buttons do.
          if (this.strayLabel()) this.strayView()?.vote(action.direction);
          else if (this.media() && !this.exhausted()) this.castVote(action.direction);
          break;
        case 'volume':
          this.adjustVolume(action.volumeDelta ?? 0);
          break;
        case 'playback':
          this.togglePlayback();
          break;
        case 'zoom': {
          const imageViewer = this.imageViewer();
          if (imageViewer && action.zoomDirection) {
            if (action.zoomDirection === 'in') imageViewer.zoomIn();
            else imageViewer.zoomOut();
          }
          break;
        }
        case 'rotate': {
          const imageViewer = this.imageViewer();
          if (imageViewer && action.rotateDirection) {
            if (action.rotateDirection === 'left') imageViewer.rotateLeft();
            else imageViewer.rotateRight();
          }
          break;
        }
        case 'blur':
          // The item being voted on, never the reference beside it: its
          // image, or its video (#5698).
          (this.imageViewer() ?? this.videoPlayer())?.toggleBlur();
          break;
        case 'reference':
          this.faceReference()?.next();
          break;
        case 'originals':
          this.evenOut.showOriginals.set(action.held === true);
          break;
        case 'navigate':
          // Navigation moves the selection, never the labels, so an exhausted
          // queue is no reason to block it — walking back to a voted item is
          // one of the ways *out* of that state. `disabled` still gates it:
          // there the host is mid-score and owns the selection.
          if (action.navDirection && !this.disabled()) {
            this.navigateRequested.emit(action.navDirection);
          }
          break;
        case 'undo':
          if (!this.disabled() && !this.isVoting() && !this.hostVotes() && !this.readOnly()) this.voteState.undo();
          break;
        case 'redo':
          if (!this.disabled() && !this.isVoting() && !this.hostVotes() && !this.readOnly()) this.voteState.redo();
          break;
      }
    });
    this.voteState.toast$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((t) => this.showUndoToast(t.action, t.mediaName));
  }

  private showUndoToast(action: 'undo' | 'redo', mediaName: string): void {
    const verb = action === 'undo' ? 'Undid vote on' : 'Redid vote on';
    this.undoToastText.set(`${verb} ${mediaName}`);
    if (this.undoToastTimer) clearTimeout(this.undoToastTimer);
    this.undoToastTimer = setTimeout(() => {
      this.undoToastText.set(null);
      this.undoToastTimer = null;
    }, 2000);
  }

  /** Whether to offer the Clean/Original toggle: only items some cleaner
   *  actually rewrote carry a pre-clean snapshot to switch to. */
  get hasOriginalPayload(): boolean {
    return this.media()?.has_original === true;
  }

  setPayloadVariant(variant: PayloadVariant): void {
    this.payloadVariant.set(variant);
  }

  get mediaType(): string {
    return this.media()?.media_type || 'audio';
  }

  /** Whether the metadata grid has a Media Type row: not on a server locked to
   *  the item's type, where it could be nothing else (#5106). */
  get showMediaTypeField(): boolean {
    return !isSoloMediaType(this.settingsState.settingsSignal()?.solo_media_type, this.mediaType);
  }

  /**
   * The viewer the focused item is shown in. A type with no viewer of its own
   * goes to the image viewer when it has a still to paint (the served
   * `has_thumbnail`, which `/api/medias/<id>/image` serves through the type's
   * `image_response`), and to the document viewer's raw embed otherwise. So a
   * face crop gets zoom, rotate and the full pane instead of the `<object>`'s
   * 300×150 default box (#4771), and the next convert-in still type does too,
   * with no edit here.
   */
  get viewer(): CenterViewer {
    const type = this.mediaType;
    if (OWN_VIEWER_TYPES.has(type)) return type as CenterViewer;
    return this.mediaTypeCaps.usesThumbnails(type) ? 'image' : 'document';
  }

  /**
   * Whether the Face compare layout (#5642) is offered on the focused item: a
   * face, with a detector active to say who is being looked for. Only then is
   * there a reference to put beside it, so only then does the toggle show.
   */
  get compareOffered(): boolean {
    return this.mediaType === 'face' && this.viewer === 'image' && !!this.activeDetector.activeId();
  }

  /** The reference pane is on screen: offered, and not turned off. */
  get compareOn(): boolean {
    return this.compareOffered && this.faceCompare();
  }

  toggleFaceCompare(): void {
    this.faceCompare.set(!this.faceCompare());
    this.settingsState.update({ face_compare: this.faceCompare() }).subscribe();
  }

  toggleWider(): void {
    this.faceRefs.toggleWider();
  }

  /** The embedder names bound to the focused media (the v3 trio).  Prefers the
   *  full ``embeddings`` key set the backend now ships under ``embedders``;
   *  falls back to the singular primary for older payloads. */
  private boundEmbedderNames(): string[] {
    const m = this.media();
    if (!m) return [];
    if (m.embedders && m.embedders.length > 0) return m.embedders;
    return m.embedder ? [m.embedder] : [];
  }

  /** Capability listing for an embedder name, or ``undefined`` when unknown. */
  private infoFor(name: string): EmbedderInfo | undefined {
    const infos = this.embedderInfos();
    if (!name || infos.length === 0) return undefined;
    return infos.find((e) => e.name === name);
  }

  /** Whether ANY embedder bound to the active dataset emits a best-match region
   *  overlay.  Gates the Highlight toggle: patch-region embedders (DINOv2/v3,
   *  EUPE) emit the argmax-patch region and structural embedders (SIFT/VLAD)
   *  emit the RANSAC inlier box — both ride the same ``best_region`` overlay
   *  machinery, so either capability shows the toggle.  Checking the whole trio
   *  (not just the primary) means a dataset whose primary is a text embedder but
   *  also binds a patch/structural one still offers the overlay.  Defaults to
   *  false when the embedders are unknown so a dead toggle never appears. */
  get regionOverlayCapable(): boolean {
    return this.boundEmbedderNames().some((n) => {
      const info = this.infoFor(n);
      return info?.supports_patch_regions === true || info?.supports_geometric_verification === true;
    });
  }

  /** Whether a box drawn on the focused item would mean anything, which decides
   *  whether the image viewer draws one (Marquee, Shift-drag). An image always
   *  offers it: the box is kept on the label, and a patch embedder trains on
   *  it, even one on another dataset the labels later go to. Any other still
   *  type offers it only when a bound embedder reads regions; a face's embedder
   *  embeds the whole face, so a box there would only crop its Good-pile tile
   *  and train nothing (#4771). */
  get regionDrawOffered(): boolean {
    if (this.hostVotes()) return false;
    return this.mediaType === 'image' || this.regionOverlayCapable;
  }

  /** Whether the active dataset binds a structural embedder (instance matching).
   *  Drives the marquee copy: for structural datasets the region box is
   *  constitutive — it *defines* the template to match — so the affordance
   *  nudges "box the pattern you want to match" rather than the generic
   *  salient-area region hint. */
  get structuralDataset(): boolean {
    return this.boundEmbedderNames().some((n) => this.infoFor(n)?.supports_geometric_verification === true);
  }

  /** Marquee button tooltip. Structural datasets nudge toward boxing the
   *  pattern to match (the box defines the template); other datasets get the
   *  generic region-draw copy. */
  get marqueeTitle(): string {
    return this.structuralDataset
      ? 'Marquee: drag to box the pattern you want to match (Shift+drag also works)'
      : 'Marquee: drag to draw a region (Shift+drag also works)';
  }

  /** Accessible label for the marquee toggle, mirroring `marqueeTitle`. */
  get marqueeAriaLabel(): string {
    return this.structuralDataset ? 'Marquee: box the pattern to match' : 'Marquee: draw region';
  }

  /** The focused media's best-match region from the most recent sort/train,
   *  looked up by id from the in-memory sort results. On a patch dataset that is
   *  the winning row of the backend's max-pool: a **single grid cell** of the
   *  patch grid (~7% of the image's side on a DINOv3 14x14), or the whole image
   *  when the image-level row won. Structural datasets send the RANSAC inlier
   *  box instead. ``null`` when the media wasn't scored or carries no region.
   *  Passed to the image viewer, which draws it only while Highlight is toggled
   *  on - and which suppresses the whole-image case, so a winning image-level
   *  row draws no frame. */
  get highlightBox(): RegionBox | null {
    const media = this.media();
    if (!media) return null;
    const id = media.id;
    const box = this.sortState.sortOrder?.find((s) => s.id === id)?.bestRegion;
    if (!box || box.length !== 4) return null;
    return [box[0], box[1], box[2], box[3]];
  }

  get isGood(): boolean {
    const media = this.media();
    if (!media) return false;
    return this.hostVotes() ? this.hostVote() === 'good' : this.voteState.effectiveGood(media.id);
  }

  get isBad(): boolean {
    const media = this.media();
    if (!media) return false;
    return this.hostVotes() ? this.hostVote() === 'bad' : this.voteState.effectiveBad(media.id);
  }

  get customMetadata(): Record<string, unknown> {
    const media = this.media();
    if (!media) return {};
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    return (media as any)['custom_metadata'] as Record<string, unknown> || {};
  }

  /**
   * Leave for the Dashboard. Offered from the "nothing left" pane because that
   * is where the work ends: the remaining moves are picking another dataset or
   * detector, and both live there. Every other exit from this pane — undo,
   * export, reviewing the piles — is already a control the user can see.
   */
  goToDashboard(): void {
    this.router.navigate(['/dashboard']);
  }

  /** Human-readable label for an item used in undo toasts. */
  private mediaDisplayName(media: Media): string {
    return media.filename || media.origin_name || `#${media.id}`;
  }

  /** Template-bound metadata cell; see {@link formatMetadataValue}. */
  formatMetadataValue(label: string, value: unknown): string {
    return formatMetadataValueUtil(label, value);
  }

  toggleMetadata(): void {
    this.showMetadata.set(!this.showMetadata());
    this.settingsState.update({ show_metadata: this.showMetadata() }).subscribe();
  }

  castVote(vote: 'good' | 'bad'): void {
    const media = this.media();
    if (!media || this.isVoting() || this.exhausted() || this.readOnly()) return;

    // Region annotations only attach to yes-votes (salient-area semantics).
    // A no-vote with a box drawn arms a sticky discard-confirm state; the first
    // ← shake-pulses the box and surfaces a hint; only a second ← while armed
    // throws the box away and votes no. The state has no timeout: a time-based
    // modal would expire silently and surprise the user. Esc, mouse-on-box, a
    // fresh Shift-drag, or item navigation clear armed without voting.
    if (vote === 'bad' && this.currentRegionBox && !this.pendingBadConfirm()) {
      this.pendingBadConfirm.set(true);
      this.imageViewer()?.pulseRegionBox();
      return;
    }

    const regionBox = vote === 'good' ? this.currentRegionBox : null;
    // The vote belongs to the item that was selected when the key was pressed.
    // Selection can move while the request is in flight (or during the 180ms
    // swipe animation below), so pin the id here rather than re-reading the
    // input later; otherwise the emit carries a new item's id with this vote.
    const votedId = media.id;
    this.pendingBadConfirm.set(false);
    this.isVoting.set(true);

    // A host-owned vote goes to the host as it is cast; it sends it itself.
    if (this.hostVotes()) {
      this.landVote(vote, votedId);
      return;
    }
    this.voteState
      .submitToggleVoteAndRecord(media.id, vote, this.mediaDisplayName(media), regionBox)
      .subscribe({
        next: () => this.landVote(vote, votedId),
        error: () => {
          this.isVoting.set(false);
        },
      });
  }

  /** The vote is in: swipe the item off (when animations are on) and hand the vote to the host. */
  private landVote(vote: 'good' | 'bad', votedId: number): void {
    const animate = this.showAnimations() && !!this.media() && !prefersReducedMotion();
    if (animate) {
      this.swipeParked.set(false);
      this.swipeClass.set(vote === 'good' ? 'swipe-right' : 'swipe-left');
      this.spinningVote.set(vote);
      if (this.spinTimer) clearTimeout(this.spinTimer);
      this.spinTimer = setTimeout(() => this.spinningVote.set(null), 300);
      setTimeout(() => {
        this.mediaVoted.emit({ id: votedId, vote });
        this.isVoting.set(false);
        // Park rather than clear: the un-pin effect in the constructor
        // decides when the node comes back. This has to follow the emit,
        // because the host's handler is what starts (or skips) the
        // advance that effect waits on.
        this.swipeParked.set(true);
      }, 180);
    } else {
      this.mediaVoted.emit({ id: votedId, vote });
      this.isVoting.set(false);
    }
  }

  /** True while a Shift-drag (or the sticky Marquee toggle) would draw a region.
   *  Drives the panel-wide crosshair, which is the only affordance saying the
   *  gesture reaches past the image into the space below it. */
  get regionDrawActive(): boolean {
    return this.viewer === 'image' && (this.imageViewer()?.regionDrawActive ?? false);
  }

  /** Off-canvas region-draw start: a Shift-drag begun on the toolbar strip, the
   *  vote row, the metadata tray or the gaps between them anchors a box at the
   *  nearest point on the image, exactly as one begun in the letterbox column
   *  beside it always has. The viewer decides whether to claim the event and
   *  ignores anything begun on an interactive control, so every click down here
   *  keeps its current behaviour. */
  onPanelMouseDown(event: MouseEvent): void {
    if (this.viewer !== 'image') return;
    // The reference pane is another face's, not spare room around this one.
    if ((event.target as Element | null)?.closest?.('vt-face-reference')) return;
    this.imageViewer()?.tryStartOffCanvasDraw(event);
  }

  onRegionBoxChange(box: RegionBox | null): void {
    this.currentRegionBox = box;
    // Clearing the box also clears any pending bad-vote confirmation;
    // there's nothing left to confirm against.
    if (!box) this.pendingBadConfirm.set(false);
  }

  /** Esc-while-armed or mouse interaction with the box: cancel armed, keep the box. */
  onArmedConfirmCanceled(): void {
    this.pendingBadConfirm.set(false);
  }

  private loadSettings(): void {
    this.settingsState.load();
  }

  private adjustVolume(delta: number): void {
    this.volume.set(Math.max(0, Math.min(1, this.volume() + delta)));
    this.audioPlayer()?.adjustVolume(delta);
    this.videoPlayer()?.adjustVolume(delta);
    this.settingsState.update({ volume: this.volume() }).subscribe();
  }

  onPlayingChanged(playing: boolean): void {
    if (this._pausedByVisibility) return;
    this.audioPlaying.set(playing);
    this.settingsState.update({ audio_playing: this.audioPlaying() }).subscribe();
  }

  private onVisibilityChange = (): void => {
    if (document.hidden) {
      if (this.audioPlaying()) {
        this._pausedByVisibility = true;
        this.stopPlayback();
      }
    } else {
      if (this._pausedByVisibility) {
        this._pausedByVisibility = false;
        this.resumePlayback();
      }
    }
  };

  private resumePlayback(): void {
    const audio = this.audioPlayer()?.audioRef()?.nativeElement;
    if (audio) audio.play().catch(() => {});
    const video = this.videoPlayer()?.videoRef()?.nativeElement;
    if (video) video.play().catch(() => {});
  }

  private togglePlayback(): void {
    this.audioPlaying.set(!this.audioPlaying());
    this.audioPlayer()?.togglePlayback();
    this.videoPlayer()?.togglePlayback();
    this.settingsState.update({ audio_playing: this.audioPlaying() }).subscribe();
  }
}
