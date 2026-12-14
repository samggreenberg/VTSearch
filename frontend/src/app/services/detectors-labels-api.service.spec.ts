import { TestBed } from '@angular/core/testing';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { provideHttpClient } from '@angular/common/http';
import { DetectorsLabelsApiService } from './detectors-labels-api.service';
import { ActiveContextService } from './active-context.service';

describe('DetectorsLabelsApiService', () => {
  let service: DetectorsLabelsApiService;
  let httpMock: HttpTestingController;

  // Stub ActiveContextService so the URL builders below are deterministic and
  // don't pull the real context graph into the test.
  const activeContextStub = {
    mediaUrl: (path: string) => `${path}?dataset_id=ds1`,
  };

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [
        provideHttpClient(),
        provideHttpClientTesting(),
        { provide: ActiveContextService, useValue: activeContextStub },
      ],
    });
    service = TestBed.inject(DetectorsLabelsApiService);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => httpMock.verify());

  it('saveLabels should POST /api/detectors/{name}/labels', () => {
    service.saveLabels('d1').subscribe();
    const req = httpMock.expectOne('/api/detectors/d1/labels');
    expect(req.request.method).toBe('POST');
    req.flush({});
  });

  it('getLabelsDetail should GET /api/detectors/{name}/labels-detail', () => {
    service.getLabelsDetail('d1').subscribe();
    const req = httpMock.expectOne('/api/detectors/d1/labels-detail');
    expect(req.request.method).toBe('GET');
    req.flush({});
  });

  it('voteLabelElement should POST the vote target', () => {
    service.voteLabelElement('d1', 'el-7', 'good').subscribe();
    const req = httpMock.expectOne('/api/detectors/d1/labels/el-7/vote');
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({ target: 'good' });
    req.flush({});
  });

  it('labelPreviewUrl routes through ActiveContextService.mediaUrl with encoded segments', () => {
    const url = service.labelPreviewUrl('my det', 'el/7');
    expect(url).toBe('/api/detectors/my%20det/labels/el%2F7/preview?dataset_id=ds1');
  });

  it('labelThumbnailUrl routes through ActiveContextService.mediaUrl with encoded segments', () => {
    const url = service.labelThumbnailUrl('d1', 'el-7');
    expect(url).toBe('/api/detectors/d1/labels/el-7/thumbnail?dataset_id=ds1');
  });
});
