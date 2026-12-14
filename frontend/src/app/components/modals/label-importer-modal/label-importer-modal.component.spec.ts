import { ComponentFixture, TestBed } from '@angular/core/testing';
import { By } from '@angular/platform-browser';

import { HttpTestingController } from '@angular/common/http/testing';
import { Subject } from 'rxjs';
import { LabelImporterModalComponent } from './label-importer-modal.component';
import { PluginFieldsFormComponent } from '../../plugin-fields-form/plugin-fields-form.component';
import { ProgressEventsService } from '../../../services/progress-events.service';
import type { LoadingTask } from '../../../models/api.models';
import { configureZoneless } from '../../../testing/zoneless-testbed';
import { settleResource, settleZoneless } from '../../../testing/settle-resource';
import { provideHttpTesting } from '../../../testing/test-providers';

describe('LabelImporterModalComponent', () => {
  let component: LabelImporterModalComponent;
  let fixture: ComponentFixture<LabelImporterModalComponent>;
  let httpMock: HttpTestingController;

  const mockImporters = [
    {
      name: 'server_json_file',
      display_name: 'JSON File',
      description: 'Import labels from a JSON file',
      fields: [{ key: 'filepath', field_type: 'text', label: 'File Path', required: true }],
    },
    {
      name: 'server_csv_file',
      display_name: 'CSV File',
      description: 'Import labels from a CSV file',
      fields: [{ key: 'filepath', field_type: 'text', label: 'File Path' }],
    },
  ];

  beforeEach(async () => {
    await configureZoneless({
      imports: [LabelImporterModalComponent],
      providers: [...provideHttpTesting()],
    }).compileComponents();

    fixture = TestBed.createComponent(LabelImporterModalComponent);
    component = fixture.componentInstance;
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  // The importer list rides an eager `rxResource` whose loader runs in a root
  // effect. `TestBed.tick()` runs that effect to issue the GET — `whenStable()`
  // can't be used here: a loading `rxResource` holds the app unstable, so it
  // would deadlock waiting for the flush. After flushing, `settleResource()`
  // commits the resolved value (microtask + tick) with no manual `detectChanges`.
  async function flushInit(): Promise<void> {
    TestBed.tick();
    httpMock.expectOne('/api/label-importers').flush(mockImporters);
    await settleResource();
  }

  /** Open the form for the importer card at *index* the way a user does (a
   *  click, so the view change is a notified one), then fill in *values*
   *  through the shared fields form. */
  async function openForm(index = 0, values: Record<string, string> = { filepath: '/data/labels.json' }) {
    await flushInit();
    (fixture.nativeElement.querySelectorAll('.picker-card')[index] as HTMLButtonElement).click();
    await settleZoneless(fixture);
    const form = fixture.debugElement.query(By.directive(PluginFieldsFormComponent))
      .componentInstance as PluginFieldsFormComponent;
    for (const [key, value] of Object.entries(values)) form.setValue(key, value);
    await settleZoneless(fixture);
    return form;
  }

  it('should create', async () => {
    await flushInit();
    expect(component).toBeTruthy();
  });

  it('should fetch importers on init', async () => {
    await flushInit();
    expect(component.importers().length).toBe(2);
  });

  it('should start in picker view', async () => {
    await flushInit();
    expect(component.view).toBe('picker');
  });

  it('should switch to form view on selection', async () => {
    await flushInit();
    component.selectImporter(mockImporters[0] as any);
    expect(component.view).toBe('form');
    expect(component.selectedImporter!.name).toBe('server_json_file');
  });

  it('should go back to picker', async () => {
    await flushInit();
    component.selectImporter(mockImporters[0] as any);
    component.back();
    expect(component.view).toBe('picker');
    expect(component.selectedImporter).toBeNull();
  });

  it('should submit form and emit imported', async () => {
    await openForm();
    vi.spyOn(component.imported, 'emit');
    component.submit();

    const req = httpMock.expectOne('/api/label-importers/import/server_json_file');
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({ filepath: '/data/labels.json' });
    req.flush({ applied: 5, message: 'Applied 5 labels' });

    expect(component.submitting()).toBe(false);
    expect(component.imported.emit).toHaveBeenCalled();
    // The post-success auto-close timer must not leak past the test.
    component.close();
  });

  it('should show error on import failure', async () => {
    await openForm();
    component.submit();

    httpMock.expectOne('/api/label-importers/import/server_json_file').flush(
      { message: 'File not found' },
      { status: 404, statusText: 'Not Found' },
    );

    expect(component.error()).toBe('File not found');
  });

  it('should render importer cards', async () => {
    await flushInit();
    const el = fixture.nativeElement as HTMLElement;
    const cards = el.querySelectorAll('.picker-card');
    expect(cards.length).toBe(2);
  });

  // #4990: the action row used to sit inside the form <div>, where vt-modal's
  // `[modal-footer]` slot never sees it (projection only matches top-level
  // content), so the buttons scrolled with the body instead of staying pinned.
  it('projects the action buttons into the modal footer', async () => {
    await flushInit();
    (fixture.nativeElement.querySelector('.picker-card') as HTMLButtonElement).click();
    await settleZoneless(fixture);
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.modal-footer .form-actions .btn--primary')?.textContent).toContain('Import');
    expect(el.querySelector('.modal-body .form-actions')).toBeNull();
  });

  // #5793: the Import button used to be live with a required field empty, so
  // the import failed only once it reached the server.
  it('keeps Import disabled until every required field has a value, and says why', async () => {
    const form = await openForm(0, {});
    const button = fixture.nativeElement.querySelector('.modal-footer .btn--primary') as HTMLButtonElement;
    expect(component.canSubmit).toBe(false);
    expect(button.disabled).toBe(true);
    expect(button.title).toBe('File Path is required');

    // Enter in a field can't get past it either.
    form.submitRequested.emit();
    httpMock.expectNone('/api/label-importers/import/server_json_file');

    form.setValue('filepath', '/data/labels.json');
    await settleZoneless(fixture);
    expect(button.disabled).toBe(false);
    expect(button.title).toBe('Import labels from JSON File');

    form.submitRequested.emit();
    httpMock.expectOne('/api/label-importers/import/server_json_file').flush({ applied: 1 });
    component.close();
  });

  it('renders the importer\'s fields through the shared form', async () => {
    await openForm(0, {});
    expect((fixture.nativeElement as HTMLElement).querySelector('#lif-filepath')).not.toBeNull();
  });

  it('says so when an importer takes no configuration', async () => {
    TestBed.tick();
    httpMock.expectOne('/api/label-importers').flush([{ name: 'bare', display_name: 'Bare', fields: [] }]);
    await settleResource();
    (fixture.nativeElement.querySelector('.picker-card') as HTMLButtonElement).click();
    await settleZoneless(fixture);

    expect((fixture.nativeElement as HTMLElement).querySelector('.importer-form .info-text')?.textContent).toContain(
      'This importer requires no additional configuration.',
    );
  });

  it('sends a chosen file as multipart', async () => {
    await flushInit();
    const file = new File(['{}'], 'labels.json');
    component.selectImporter({ name: 'upload', fields: [{ key: 'file', field_type: 'file', required: true }] } as any);
    component.fieldsState.set({ values: { file: 'labels.json' }, file, fileFieldKey: 'file', blocker: '' });

    component.submit();

    const req = httpMock.expectOne('/api/label-importers/import/upload');
    expect(req.request.body instanceof FormData).toBe(true);
    expect(((req.request.body as FormData).get('file') as File).name).toBe('labels.json');
    req.flush({ applied: 0 });
    component.close();
  });

  it('should emit closed on close', async () => {
    await flushInit();
    vi.spyOn(component.closed, 'emit');
    component.close();
    expect(component.closed.emit).toHaveBeenCalled();
  });

  it('should render Add Media to Good and Add Media to Bad buttons in picker view', async () => {
    await flushInit();
    const el = fixture.nativeElement as HTMLElement;
    const addGoodBtn = el.querySelector('.btn-add-good');
    const addBadBtn = el.querySelector('.btn-add-bad');
    expect(addGoodBtn).toBeTruthy();
    expect(addBadBtn).toBeTruthy();
    expect(addGoodBtn!.textContent!.trim()).toBe('Add Media to Good');
    expect(addBadBtn!.textContent!.trim()).toBe('Add Media to Bad');
  });

  it('should have hidden file inputs for add-to-pile', async () => {
    await flushInit();
    const hiddenInputs = fixture.nativeElement.querySelectorAll('.hidden-file-input');
    expect(hiddenInputs.length).toBe(2);
  });

  // Zoneless staleness canary: the submit error lands in an HTTP subscribe — an
  // unpatched callback under zoneless. It repaints only because `importError`
  // (merged into the `error` computed) is a signal read in the template. Drive a
  // failed import and assert the error text renders with no manual
  // `detectChanges`.
  it('repaints the error text after a failed import (zoneless canary)', async () => {
    await openForm();

    component.submit();
    httpMock.expectOne('/api/label-importers/import/server_json_file').flush(
      { message: 'Import blew up' },
      { status: 500, statusText: 'Server Error' },
    );
    await settleZoneless(fixture);

    const err = fixture.nativeElement.querySelector('.error-text') as HTMLElement;
    expect(err).toBeTruthy();
    expect(err.textContent).toContain('Import blew up');
  });

  // --- Background auto-resolve of unmatched entries (#2703) ---

  /** Start an import that hands its unmatched entries to a background task. */
  async function submitWithPendingIngest(taskId = '_labelingest_d1') {
    await openForm();
    const feed = new Subject<LoadingTask>();
    vi.spyOn(TestBed.inject(ProgressEventsService), 'detectorTaskUntilDone$').mockReturnValue(
      feed.asObservable(),
    );
    component.submit();
    httpMock.expectOne('/api/label-importers/import/server_json_file').flush({
      applied: 3,
      skipped: 0,
      missing_count: 0,
      missing: [],
      ingest_task_id: taskId,
      ingest_pending_count: 2,
      failed_count: 0,
      failed: [],
      message: 'Applied 3 label(s), skipped 0. Resolving 2 missing element(s)…',
    });
    return feed;
  }

  it('stays busy while the auto-resolve task runs, then reports the totals', async () => {
    const feed = await submitWithPendingIngest();
    // The response landed, but the import isn't done: the missing entries are
    // still being fetched, so the dialog keeps its progress affordance.
    expect(component.submitting()).toBe(true);

    feed.next({ task_id: '_labelingest_d1', status: 'loading', current: 1, total: 2 } as LoadingTask);
    expect(component.ingestTask()?.current).toBe(1);
    expect(component.ingestBar).toEqual({ value: 1, max: 2, indeterminate: false });

    feed.next({
      task_id: '_labelingest_d1',
      status: 'idle',
      ingest_result: { ingested: 2, applied: 2, unresolved: 0, failed: 0 },
    } as LoadingTask);
    feed.complete();

    expect(component.submitting()).toBe(false);
    expect(component.ingestTask()).toBeNull();
    // 3 applied in the request + 2 the background pass resolved.
    expect(component.successMessage()).toBe(
      'Applied 5 label(s). Auto-resolved 2 missing element(s) from their sources.',
    );
    expect(component.error()).toBe('');
    component.close();
  });

  it('surfaces entries the auto-resolve pass could not reach', async () => {
    const feed = await submitWithPendingIngest();
    feed.next({
      task_id: '_labelingest_d1',
      status: 'idle',
      ingest_result: { ingested: 0, applied: 0, unresolved: 2, failed: 0 },
    } as LoadingTask);
    feed.complete();

    expect(component.successMessage()).toBe('Applied 3 label(s).');
    expect(component.error()).toBe(
      '2 element(s) could not be resolved from their original sources.',
    );
    component.close();
  });

  it('reports a failed auto-resolve task as an error', async () => {
    const feed = await submitWithPendingIngest();
    feed.next({ task_id: '_labelingest_d1', status: 'idle', error: 'origin unreachable' } as LoadingTask);
    feed.complete();

    expect(component.submitting()).toBe(false);
    expect(component.error()).toBe('Could not resolve the missing elements: origin unreachable');
    component.close();
  });

  // #5661: an `rxResource`'s `value()` throws once its read fails, and the
  // importer list read it straight through. So a failed list read threw from the
  // template, and the "Failed to load" message beside the list never rendered.
  it('shows "Failed to load label importers" when the list read fails', async () => {
    TestBed.tick();
    httpMock
      .expectOne('/api/label-importers')
      .flush({ message: 'boom' }, { status: 500, statusText: 'Internal Server Error' });
    await settleZoneless(fixture);

    expect(component.importers()).toEqual([]);
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.error-text')?.textContent).toContain('Failed to load label importers');
    // An empty list says nothing about what exists when the read failed.
    expect(el.textContent).not.toContain('No label importers available');
    expect(el.querySelectorAll('.picker-card').length).toBe(0);
  });
});
