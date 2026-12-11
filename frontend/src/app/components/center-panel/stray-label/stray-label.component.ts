import { ChangeDetectionStrategy, Component, computed, effect, input, output, signal } from '@angular/core';

import { BlurDirective } from '../../../directives/blur.directive';
import { VotingOverlayComponent } from '../voting-overlay/voting-overlay.component';

/**
 * A detector's stored label whose item is not in the loaded dataset, as the
 * centre panel shows it (#5769): typically a label voted on another dataset,
 * which the Good / Bad pile lists with a "(not in the current dataset)" tile.
 * The host builds it from the live labelset, so a flip moves {@link label} and
 * a removal drops the whole thing.
 */
export interface StrayLabel {
  /** The labelset element's id: what a vote on it is sent by. */
  id: string;
  name: string;
  label: 'good' | 'bad';
  /** The pile tile's thumbnail URL, or `''` when the media type draws none. */
  thumbnailUrl: string;
  /** The thumbnail is an audio waveform: an alpha mask tinted by CSS (#2369), not a picture. */
  isAudio: boolean;
  /** Shown when there is no thumbnail, or it fails to load. */
  fallbackIcon: string;
  /** The server's blur answer for the label's own stored metadata (#5689). */
  blurred: boolean;
}

/** What a vote on the stray label asks of the host. */
export interface StrayLabelVote {
  id: string;
  vote: 'good' | 'bad';
}

/**
 * The centre panel's view of a {@link StrayLabel} (#5769). The item is not in
 * the dataset, so there are no bytes to put in a viewer: the pane shows the
 * thumbnail the pile has, says why that is all it shows, and keeps the Good /
 * Bad row live, so the label can still be changed from here.
 *
 * **Flipping** the label (the other button) is sent at once: the label stays
 * in a pile, so voting again flips it back. **Removing** it (the button that
 * matches its label, which toggles it off, as everywhere else) is not so easy
 * to take back: the item is not in this dataset, so nothing here can label it
 * again, and undo walks this dataset's votes only. So the first press arms the
 * removal and says so, and only a second press sends it. The same
 * second-press shape as a Bad vote that would throw away a drawn box: no
 * timeout, and Esc or the other button disarms it.
 */
@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-stray-label',
  standalone: true,
  imports: [BlurDirective, VotingOverlayComponent],
  templateUrl: './stray-label.component.html',
  styleUrl: './stray-label.component.scss',
  host: {
    '(window:keydown)': 'onWindowKeydown($event)',
  },
})
export class StrayLabelComponent {
  readonly label = input.required<StrayLabel>();
  /** Voting is momentarily blocked: votes are dropped, the buttons look normal. */
  readonly disabled = input(false);
  /** The detector is a received, read-only copy: the buttons are disabled, with Fork. */
  readonly readOnly = input(false);

  readonly voted = output<StrayLabelVote>();
  readonly fork = output<void>();

  /** A press of the label's own button is waiting on a second to remove it. */
  readonly removeArmed = signal(false);
  /** The thumbnail URL that failed to load: the icon stands in for it. */
  private readonly failedUrl = signal<string | null>(null);

  readonly showThumbnail = computed(() => {
    const url = this.label().thumbnailUrl;
    return url !== '' && url !== this.failedUrl();
  });

  /** CSS `url()` for the waveform mask. */
  readonly maskImage = computed(() => `url(${this.label().thumbnailUrl})`);

  /** The button that would remove the label, by its key and its name. */
  readonly removeKey = computed(() => (this.label().label === 'good' ? '→' : '←'));
  readonly removeButton = computed(() => (this.label().label === 'good' ? 'Good' : 'Bad'));

  /**
   * Which label is on screen, and as what. A string, so the labelset poll
   * handing over an identical label as a new object does not count as a change.
   */
  private readonly shownAs = computed(() => `${this.label().id}\u0000${this.label().label}`);

  constructor() {
    // A different label, or this one flipped: an armed removal was about what was on screen before.
    effect(() => {
      this.shownAs();
      this.removeArmed.set(false);
    });
  }

  /** A vote on the label, from its buttons or the host's vote keys. */
  vote(direction: 'good' | 'bad'): void {
    if (this.disabled() || this.readOnly()) return;
    const label = this.label();
    if (direction === label.label && !this.removeArmed()) {
      this.removeArmed.set(true);
      return;
    }
    this.removeArmed.set(false);
    this.voted.emit({ id: label.id, vote: direction });
  }

  onThumbnailError(): void {
    this.failedUrl.set(this.label().thumbnailUrl);
  }

  /** Esc disarms a removal, as it does a Bad vote's box discard; with nothing armed it is not ours. */
  onWindowKeydown(event: KeyboardEvent): void {
    if (event.key !== 'Escape' || !this.removeArmed()) return;
    // The Esc that closes a modal is the modal's.
    if (document.querySelector('.modal-backdrop')) return;
    event.preventDefault();
    this.removeArmed.set(false);
  }
}
