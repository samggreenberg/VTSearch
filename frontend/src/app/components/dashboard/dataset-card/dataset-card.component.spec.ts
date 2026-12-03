import { ComponentFixture, TestBed } from '@angular/core/testing';
import { DatasetCardComponent } from './dataset-card.component';
import { DashboardLoadingTasksService } from '../../../services/dashboard-loading-tasks.service';
import { MediaTypeCapabilityService } from '../../../services/media-type-capability.service';
import { provideZoneless } from '../../../testing/zoneless-testbed';
import { settleZoneless } from '../../../testing/settle-resource';

describe('DatasetCardComponent', () => {
  let component: DatasetCardComponent;
  let fixture: ComponentFixture<DatasetCardComponent>;

  const mockDataset = {
    id: 'd1',
    name: 'Test Dataset',
    media_type: 'audio',
    num_items: 100,
    num_dupes: 5,
    created_at: 1700000000,
    loaded: true,
  };

  // Stub the loading-tasks service so the card doesn't drag in the real
  // SSE/HTTP DI chain; the card only reads `isCancelling` for the badge.
  let cancellingIds: Set<string>;

  beforeEach(async () => {
    cancellingIds = new Set<string>();
    await TestBed.configureTestingModule({
      imports: [DatasetCardComponent],
      providers: [
        ...provideZoneless(),
        {
          provide: DashboardLoadingTasksService,
          useValue: { isCancelling: (id: string) => cancellingIds.has(id) },
        },
      ],
    }).compileComponents();

    // The Type cell's icon comes from the served media-type registry, which
    // the dashboard loads; seed it as the backend serves it.
    TestBed.inject(MediaTypeCapabilityService).infos.set([
      { type_id: 'audio', name: 'Audio', icon: 'audio' },
      { type_id: 'face', name: 'Face', icon: 'face' },
      { type_id: 'point_cloud', name: 'Point Cloud', icon: 'cubes' },
    ]);

    fixture = TestBed.createComponent(DatasetCardComponent);
    component = fixture.componentInstance;
    fixture.componentRef.setInput('dataset', { ...mockDataset });
    // The card only renders middle columns listed in columnOrder; the
    // dashboard supplies this ordering. Provide a representative set so the
    // media-type and item-count cells render.
    fixture.componentRef.setInput('columnOrder', ['media_type', 'num_items', 'created_at']);
    await settleZoneless(fixture);
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });

  it('should display dataset name', () => {
    const el = fixture.nativeElement as HTMLElement;
    expect(el.textContent).toContain('Test Dataset');
  });

  it('should display capitalized media type with icon', () => {
    const el = fixture.nativeElement as HTMLElement;
    expect(el.textContent).toContain('Audio');
    expect(el.querySelector('.type-icon')).toBeTruthy();
  });

  // #5178: the cell once hardcoded five types' SVGs, so Face rows had none.
  it('shows the served icon for every media type, face and a third-party one included', async () => {
    for (const mediaType of ['face', 'point_cloud']) {
      fixture.componentRef.setInput('dataset', { ...mockDataset, media_type: mediaType });
      await settleZoneless(fixture);
      const el = fixture.nativeElement as HTMLElement;
      expect(el.querySelector('.type-icon'), mediaType).toBeTruthy();
      expect(component.typeIcon).toBe(mediaType === 'face' ? 'face' : 'cubes');
    }
  });

  it('shows no icon for a type the registry does not list', async () => {
    fixture.componentRef.setInput('dataset', { ...mockDataset, media_type: 'mystery' });
    await settleZoneless(fixture);
    const el = fixture.nativeElement as HTMLElement;
    expect(el.textContent).toContain('Mystery');
    expect(el.querySelector('.type-icon')).toBeNull();
  });

  it('should display item count', () => {
    const el = fixture.nativeElement as HTMLElement;
    expect(el.textContent).toContain('100');
  });

  it('leaves the Items count plain for a dataset that dropped nothing', () => {
    expect(fixture.nativeElement.querySelector('.dropped-count')).toBeFalsy();
  });

  // Issue #5732: a dataset that lost items says so on its row, after the toast
  // is gone, without widening the Items column: the count goes red, and its
  // tooltip points at Stats.
  it('reddens the Items count of a dataset that dropped items, with a tooltip pointing at Stats', async () => {
    fixture.componentRef.setInput('dataset', { ...mockDataset, num_items: 1234, num_dropped: 4 });
    await settleZoneless(fixture);

    const count = fixture.nativeElement.querySelector('.dropped-count') as HTMLElement;
    expect(count.textContent?.trim()).toBe('1,234');
    expect(count.title).toBe('1,234 items. Some dropped. Check Stats for more detail.');
    expect((fixture.nativeElement as HTMLElement).textContent).not.toContain('dropped');
  });

  it('says "item", not "items", in the dropped tooltip of a one-item dataset', async () => {
    fixture.componentRef.setInput('dataset', { ...mockDataset, num_items: 1, num_dropped: 2 });
    await settleZoneless(fixture);

    const count = fixture.nativeElement.querySelector('.dropped-count') as HTMLElement;
    expect(count.title).toBe('1 item. Some dropped. Check Stats for more detail.');
  });

  it('should hide the load button when already loaded', () => {
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.load-btn')).toBeFalsy();
  });

  it('should show the load button when not loaded', async () => {
    fixture.componentRef.setInput('dataset', { ...mockDataset, loaded: false });
    await settleZoneless(fixture);
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.load-btn')).toBeTruthy();
  });

  // #5740: not `load`, which Angular would also bind as a native DOM listener.
  it('emits loadDataset from the Load button', async () => {
    fixture.componentRef.setInput('dataset', { ...mockDataset, loaded: false });
    await settleZoneless(fixture);
    vi.spyOn(component.loadDataset, 'emit');
    (fixture.nativeElement.querySelector('.load-btn') as HTMLElement).click();
    expect(component.loadDataset.emit).toHaveBeenCalled();
  });

  it('should enter rename mode on rename button click', async () => {
    const el = fixture.nativeElement as HTMLElement;
    const renameBtn = el.querySelector('.edit-btn') as HTMLElement;
    renameBtn.click();
    await settleZoneless(fixture);
    expect(component.editing).toBe(true);
    expect(component.editName).toBe('Test Dataset');
    expect(el.querySelector('.inline-edit')).toBeTruthy();
  });

  it('should focus the rename input after clicking rename', async () => {
    const el = fixture.nativeElement as HTMLElement;
    const renameBtn = el.querySelector('.edit-btn') as HTMLElement;
    renameBtn.click();
    // Settle renders the .inline-edit input; the focus setTimeout queued in
    // beginRename() then runs against the live element.
    await settleZoneless(fixture);
    await settleZoneless(fixture);
    const input = el.querySelector('.inline-edit') as HTMLInputElement;
    expect(document.activeElement).toBe(input);
  });

  it('should emit rename on Enter key', () => {
    vi.spyOn(component.rename, 'emit');
    component.editing = true;
    component.editName = 'New Name';
    component.onRenameKeydown(new KeyboardEvent('keydown', { key: 'Enter' }));
    expect(component.rename.emit).toHaveBeenCalledWith('New Name');
    expect(component.editing).toBe(false);
  });

  it('should cancel rename on Escape key', () => {
    vi.spyOn(component.rename, 'emit');
    component.editing = true;
    component.editName = 'New Name';
    component.onRenameKeydown(new KeyboardEvent('keydown', { key: 'Escape' }));
    expect(component.rename.emit).not.toHaveBeenCalled();
    expect(component.editing).toBe(false);
  });

  it('should not emit rename when name unchanged', () => {
    vi.spyOn(component.rename, 'emit');
    component.editing = true;
    component.editName = 'Test Dataset';
    component.confirmRename();
    expect(component.rename.emit).not.toHaveBeenCalled();
  });

  it('should emit delete from the inline delete button', () => {
    vi.spyOn(component.delete, 'emit');
    const el = fixture.nativeElement as HTMLElement;
    (el.querySelector('.delete-btn') as HTMLElement).click();
    expect(component.delete.emit).toHaveBeenCalled();
  });

  it('should drop the inline verbs from the overflow menu', async () => {
    const el = fixture.nativeElement as HTMLElement;
    (el.querySelector('.overflow-btn') as HTMLElement).click();
    await settleZoneless(fixture);
    const labels = Array.from(el.querySelectorAll('.menu-item')).map((b) => b.textContent?.trim());
    // Loaded, single-user dataset. Only Delete is inline (plus Load when
    // unloaded), so the ⋯ overflow still carries Browse alongside the tail;
    // Delete is dropped, Load is hidden (loaded), Edit-access is single-user-hidden.
    expect(labels).toEqual(['Browse dataset', 'Run AutoFind', 'Rename', 'Stats']);
  });

  it('should offer Run AutoFind in the overflow menu only when an AutoFind detector applies', async () => {
    vi.spyOn(component.autofind, 'emit');
    const el = fixture.nativeElement as HTMLElement;
    const autofindItem = () =>
      Array.from(el.querySelectorAll<HTMLButtonElement>('.menu-item')).find((b) => b.textContent?.trim() === 'Run AutoFind');

    (el.querySelector('.overflow-btn') as HTMLElement).click();
    await settleZoneless(fixture);
    expect(autofindItem()?.disabled).toBe(true);
    component.dismissContextMenu();

    fixture.componentRef.setInput('autofindDetectorCount', 2);
    await settleZoneless(fixture);
    (el.querySelector('.overflow-btn') as HTMLElement).click();
    await settleZoneless(fixture);
    expect(autofindItem()?.disabled).toBe(false);
    autofindItem()!.click();
    expect(component.autofind.emit).toHaveBeenCalled();
  });

  it('should still list the inline Delete verb in the right-click context menu', async () => {
    const el = fixture.nativeElement as HTMLElement;
    el.dispatchEvent(new MouseEvent('contextmenu', { clientX: 10, clientY: 10, bubbles: true }));
    await settleZoneless(fixture);
    const labels = Array.from(el.querySelectorAll('.menu-item')).map((b) => b.textContent?.trim());
    // Right-click stays complete: Delete returns alongside the rest.
    expect(labels).toEqual(['Browse dataset', 'Run AutoFind', 'Rename', 'Stats', 'Delete']);
  });

  it('should emit browse from the overflow menu', async () => {
    vi.spyOn(component.browse, 'emit');
    const el = fixture.nativeElement as HTMLElement;
    (el.querySelector('.overflow-btn') as HTMLElement).click();
    await settleZoneless(fixture);
    const items = Array.from(el.querySelectorAll('.menu-item')) as HTMLElement[];
    const browseItem = items.find((b) => b.textContent?.includes('Browse dataset'));
    expect(browseItem).toBeTruthy();
    browseItem!.click();
    expect(component.browse.emit).toHaveBeenCalled();
  });

  it('offers People beside Browse on a Face dataset only, and emits it (#5590)', async () => {
    const el = fixture.nativeElement as HTMLElement;
    const labels = () => Array.from(el.querySelectorAll('.menu-item')).map((b) => b.textContent?.trim());

    // The audio dataset above has no people.
    (el.querySelector('.overflow-btn') as HTMLElement).click();
    await settleZoneless(fixture);
    expect(labels()).not.toContain('People');
    component.dismissContextMenu();

    vi.spyOn(component.people, 'emit');
    fixture.componentRef.setInput('dataset', { ...mockDataset, media_type: 'face' });
    await settleZoneless(fixture);
    (el.querySelector('.overflow-btn') as HTMLElement).click();
    await settleZoneless(fixture);
    expect(labels()).toEqual(['Browse dataset', 'People', 'Run AutoFind', 'Rename', 'Stats']);
    Array.from(el.querySelectorAll<HTMLElement>('.menu-item'))
      .find((b) => b.textContent?.trim() === 'People')!
      .click();
    expect(component.people.emit).toHaveBeenCalled();
  });

  it("keeps the actions column beside a people fit's bar, with the face waggling there", async () => {
    fixture.componentRef.setInput('dataset', { ...mockDataset, media_type: 'face' });
    fixture.componentRef.setInput('taskKind', 'people');
    fixture.componentRef.setInput('loadingTask', {
      status: 'building',
      message: 'Finding people among 40 faces…',
      current: 3,
      total: 10,
      task_id: '__peopleprep__d1',
      name: '',
      created_at: 0,
      dataset_id: 'd1',
      error: '',
    });
    await settleZoneless(fixture);
    const el = fixture.nativeElement as HTMLElement;
    expect(el.textContent).toContain('Finding people');
    const waggle = el.querySelector('.actions-col .card-icon-btn');
    expect(waggle?.getAttribute('title')).toBe('Finding people…');
  });

  it('should format dates', () => {
    expect(component.formatDate(1700000000)).toMatch(/\d/);
    expect(component.formatDate(null)).toBe('-');
    expect(component.formatDate(0)).toBe('-');
  });

  it('should apply selected class via host binding', async () => {
    fixture.componentRef.setInput('selected', true);
    await settleZoneless(fixture);
    expect(fixture.nativeElement.classList.contains('selected')).toBe(true);
  });

  it('shows a disabled "Cancelling…" badge on the loading row once its task is cancelling', async () => {
    const task = { task_id: 'load-1', status: 'running', current: 0, total: 0 };
    fixture.componentRef.setInput('loadingTask', task);
    await settleZoneless(fixture);
    // Before cancel: a live Cancel button.
    let btn = (fixture.nativeElement as HTMLElement).querySelector('.jp__cancel') as HTMLButtonElement;
    expect(btn.disabled).toBe(false);
    expect(btn.textContent?.trim()).toBe('Cancel');

    // The service now reports this task as cancelling; re-flow the input so
    // the getter re-reads the stub.
    cancellingIds.add('load-1');
    fixture.componentRef.setInput('loadingTask', { ...task });
    await settleZoneless(fixture);

    btn = (fixture.nativeElement as HTMLElement).querySelector('.jp__cancel') as HTMLButtonElement;
    expect(btn.disabled).toBe(true);
    expect(btn.textContent?.trim()).toBe('Cancelling…');
  });

  it('gives the name no import tooltip for a dataset with no import siblings', () => {
    const name = (fixture.nativeElement as HTMLElement).querySelector('.dataset-name') as HTMLElement;
    expect(name.hasAttribute('title')).toBe(false);
  });

  it('names the siblings on hover, with no category badge, for a multi-dataset import (#4747, #5461)', async () => {
    fixture.componentRef.setInput('dataset', {
      ...mockDataset,
      name: 'Photos – Face',
      media_type: 'face',
      import_group: 'g1',
      output_category: 'face',
    });
    fixture.componentRef.setInput('importSiblings', ['Photos – Image']);
    await settleZoneless(fixture);

    const el = fixture.nativeElement as HTMLElement;
    const name = el.querySelector('.dataset-name') as HTMLElement;
    // The name already says "Face" and so does the Type column: no third copy.
    expect(name.textContent?.trim()).toBe('Photos – Face');
    expect(el.querySelector('.name-cell')?.textContent).not.toMatch(/Face\s*Face/);
    expect(name.title).toBe('Imported together with Photos – Image');
  });

  it('lists several siblings in the tooltip one per line (#5532)', async () => {
    fixture.componentRef.setInput('dataset', { ...mockDataset, name: 'Photos – Face', import_group: 'g1' });
    fixture.componentRef.setInput('importSiblings', ['Photos – Image', 'Photos – Document']);
    await settleZoneless(fixture);

    const name = (fixture.nativeElement as HTMLElement).querySelector('.dataset-name') as HTMLElement;
    expect(name.title).toBe('Imported together with:\n• Photos – Image\n• Photos – Document');
  });

  // A `nowrap` cell's narrowest width is its whole text, so a long name or
  // readers list once pushed the table past its container and cut the Actions
  // column off (#5731). `.cell-clamp` lets these two give way instead; jsdom
  // has no layout, so this pins the wiring and the browser check stays manual.
  it('lets the name and the readers list give way to the other columns (#5731)', async () => {
    fixture.componentRef.setInput('dataset', { ...mockDataset, readers: ['alice', 'bob'] });
    fixture.componentRef.setInput('columnOrder', ['media_type', 'readers']);
    await settleZoneless(fixture);

    const clamped = Array.from((fixture.nativeElement as HTMLElement).querySelectorAll('.cell-clamp'));
    expect(clamped.map((el) => el.textContent?.trim())).toEqual(['Test Dataset', 'alice, bob']);
  });
});
