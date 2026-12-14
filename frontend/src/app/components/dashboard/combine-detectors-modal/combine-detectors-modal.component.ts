import { ChangeDetectionStrategy, Component, inject, input, OnInit, output, signal } from '@angular/core';
import { TitleCasePipe } from '@angular/common';

import { FormsModule } from '@angular/forms';
import { ModalComponent } from '../../modal/modal.component';
import { DetectorsRegistryApiService } from '../../../services/detectors-registry-api.service';
import type { DetectorRegistryCombineResponse } from '../../../generated/api-client/models/detector-registry-combine-response';
import { DetectorRegistryEntry } from '../../../generated/api-client/models/detector-registry-entry';
import { apiErrorMessage } from '../../../utils/api-error';
import { isSoloMediaType } from '../../../utils/solo-media-type';

interface SourceRow {
  id: string;
  name: string;
  numLabels: number;
  textQuery: string;
}

@Component({
  changeDetection: ChangeDetectionStrategy.OnPush,
  selector: 'vt-combine-detectors-modal',
  standalone: true,
  imports: [FormsModule, ModalComponent, TitleCasePipe],
  templateUrl: './combine-detectors-modal.component.html',
  styleUrl: './combine-detectors-modal.component.scss',
})
export class CombineDetectorsModalComponent implements OnInit {
  private detectorsRegistryApi = inject(DetectorsRegistryApiService);

  /** Trainable models the user has selected on the dashboard. */
  readonly sources = input<DetectorRegistryEntry[]>([]);
  /** All registered model names; used for inline name-collision check. */
  readonly existingNames = input<string[]>([]);
  /** The server's one media type when it is locked to one, from the
   *  Dashboard; see {@link showMediaType}. */
  readonly soloMediaType = input<string | null>(null);

  readonly closed = output<void>();
  readonly created = output<string>();

  newName = '';
  conflictPolicy: 'drop' = 'drop';
  // Signals, mirroring the sibling combine-datasets-modal: written from the
  // async combine subscribe, which under zoneless + OnPush schedules no
  // repaint of its own. Plain fields left the modal stuck on "Combining…"
  // with both buttons disabled and the server error hidden.
  readonly submitting = signal(false);
  readonly error = signal('');

  rows: SourceRow[] = [];
  totalLabels = 0;
  mediaType = '';

  /** Whether the summary names the sources' media type: not on a server
   *  locked to that one type, where it could be nothing else (#5106). */
  get showMediaType(): boolean {
    return !isSoloMediaType(this.soloMediaType(), this.mediaType);
  }

  ngOnInit(): void {
    this.rows = this.sources().map((m) => ({
      id: m.id,
      name: (m.name || '').trim(),
      numLabels: (m.num_training as number) ?? 0,
      textQuery: (m.text_query as string) ?? '',
    }));
    this.totalLabels = this.rows.reduce((sum, r) => sum + r.numLabels, 0);
    this.mediaType = this.sources()[0]?.media_type ?? '';
  }

  get nameCollision(): boolean {
    const trimmed = this.newName.trim();
    if (!trimmed) return false;
    return this.existingNames().some((n) => n === trimmed);
  }

  get nameValidationMessage(): string {
    const trimmed = this.newName.trim();
    if (!trimmed) return '';
    if (this.nameCollision) return `A detector named "${trimmed}" already exists.`;
    return '';
  }

  /** The next step before Combine can run, or ``''`` once it can: the
   *  button's disabled state and its tooltip both read this (#5533). */
  get submitBlocker(): string {
    if (this.rows.length < 2) return 'Select at least two detectors to combine';
    if (!this.newName.trim()) return 'New name is required';
    if (this.nameCollision) return this.nameValidationMessage;
    return '';
  }

  get canSubmit(): boolean {
    return !this.submitting() && !this.submitBlocker;
  }

  submit(): void {
    if (!this.canSubmit) return;
    const trimmed = this.newName.trim();
    const ids = this.rows.map((r) => r.id);
    this.submitting.set(true);
    this.error.set('');

    this.detectorsRegistryApi.combine(ids, trimmed, this.conflictPolicy).subscribe({
      next: (resp: DetectorRegistryCombineResponse) => {
        this.submitting.set(false);
        this.created.emit(resp?.detector?.name || trimmed);
      },
      error: (err) => {
        this.submitting.set(false);
        const status = err?.status;
        const serverMsg = apiErrorMessage(err, '');
        if (status === 422) {
          this.error.set(
            serverMsg ||
              'Every label was a conflict; no detector was created. Try fewer or more aligned sources.',
          );
        } else if (status === 409) {
          this.error.set(serverMsg || `A detector named "${trimmed}" already exists.`);
        } else if (status === 403) {
          this.error.set(serverMsg || 'You do not have access to a source detector.');
        } else if (status === 404) {
          this.error.set(serverMsg || 'A source detector was not found.');
        } else if (status === 400) {
          this.error.set(serverMsg || 'Invalid combine request.');
        } else {
          this.error.set(serverMsg || 'Failed to combine detectors.');
        }
      },
    });
  }

  close(): void {
    if (this.submitting()) return;
    this.closed.emit();
  }
}
