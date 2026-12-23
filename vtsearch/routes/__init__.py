"""Flask blueprints for organizing application routes."""

from vtsearch.routes.achievements import achievements_bp
from vtsearch.routes.auth import auth_bp
from vtsearch.routes.clusters import clusters_bp
from vtsearch.routes.auth_huggingface import hf_auth_bp
from vtsearch.routes.datasets import (
    datasets_listings_bp,
    datasets_load_bp,
    datasets_registry_bp,
    datasets_staging_bp,
    datasets_status_bp,
    datasets_ui_bp,
)
from vtsearch.routes.detectors import (
    detector_find_bp,
    detector_scoring_bp,
    detectors_export_bp,
    detectors_labels_bp,
    detectors_registry_bp,
    detectors_sharing_bp,
)
from vtsearch.routes.eval import eval_bp
from vtsearch.routes.events import events_bp
from vtsearch.routes.file_browser import file_browser_bp
from vtsearch.routes.health import health_bp
from vtsearch.routes.jobs import jobs_bp
from vtsearch.routes.labels import exporters_bp, label_importers_bp, labels_bp
from vtsearch.routes.main import main_bp
from vtsearch.routes.metrics import metrics_bp
from vtsearch.routes.media import (
    datasource_importers_bp,
    embed_bp,
    media_server_bp,
    medias_bp,
    seed_importers_bp,
)
from vtsearch.routes.line_test import line_test_bp
from vtsearch.routes.people import people_bp
from vtsearch.routes.precision_check import precision_check_bp
from vtsearch.routes.projection import projection_bp
from vtsearch.routes.sessions import sessions_bp
from vtsearch.routes.settings import settings_bp, settings_io_bp, sync_sources_bp
from vtsearch.routes.sorting import sorting_bp

__all__ = [
    "achievements_bp",
    "auth_bp",
    "clusters_bp",
    "hf_auth_bp",
    "datasets_listings_bp",
    "datasets_load_bp",
    "datasets_registry_bp",
    "datasets_staging_bp",
    "datasets_status_bp",
    "datasets_ui_bp",
    "detector_find_bp",
    "detector_scoring_bp",
    "detectors_export_bp",
    "detectors_labels_bp",
    "detectors_registry_bp",
    "detectors_sharing_bp",
    "datasource_importers_bp",
    "embed_bp",
    "eval_bp",
    "events_bp",
    "exporters_bp",
    "file_browser_bp",
    "health_bp",
    "jobs_bp",
    "label_importers_bp",
    "labels_bp",
    "line_test_bp",
    "main_bp",
    "media_server_bp",
    "medias_bp",
    "metrics_bp",
    "people_bp",
    "precision_check_bp",
    "projection_bp",
    "seed_importers_bp",
    "sessions_bp",
    "settings_bp",
    "settings_io_bp",
    "sorting_bp",
    "sync_sources_bp",
]
