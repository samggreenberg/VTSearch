"""The detector label routes take the registry's access rule (#5820).

``/api/detectors/<name>/labels…`` is keyed by name, and it once read and
rewrote any detector for whoever named it.  Each route now resolves the name
to its registry entry and applies the rule the id-keyed registry routes do:
reading or training a detector takes access, its creator or one of its
readers.  So a stranger gets 403 and changes nothing, a reader trains (saves,
imports, votes) as the creator does, and a name no registry entry holds (an
orphan labelset file) is a 404.

The test client is the ``"default"`` user; the detectors under test belong to
:data:`OTHER`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests import load_detector_and_wait
from vtscore.datasets.labelset import LabeledElement, LabelSet
from vtscore.detectors.labelset_elements import stable_element_id
from vtscore.detectors.registry import get_detector, register_detector
from vtscore.detectors.store import _detector_path, _write_detector, flush_detector_writes

OTHER = "other_user"
NAME = "Their dogs"

#: ``(case id, method, path)``: every route in ``vtsearch/routes/detectors/labels.py``.
ROUTES = [
    ("save-labels", "post", "/api/detectors/{name}/labels"),
    ("import-labels", "post", "/api/detectors/{name}/import-labels/server_json_file"),
    ("labels-detail", "get", "/api/detectors/{name}/labels-detail"),
    ("preview", "get", "/api/detectors/{name}/labels/{element}/preview"),
    ("thumbnail", "get", "/api/detectors/{name}/labels/{element}/thumbnail"),
    ("vote", "post", "/api/detectors/{name}/labels/{element}/vote"),
]
WRITES = {"save-labels", "import-labels", "vote"}


def _media(media_id: int) -> dict[str, Any]:
    from vtsearch.state import get_media

    media = get_media(media_id)
    assert media is not None
    return media


def _seed(*, readers: list[str] | None = None, register: bool = True) -> tuple[str, Path]:
    """Write :data:`NAME`'s labelset (media 1 good), registered as :data:`OTHER`'s; return ``(element id, path)``."""
    media = _media(1)
    element = LabeledElement(
        md5=media["md5"],
        label="good",
        origin=media.get("origin"),
        origin_name=media.get("origin_name", ""),
        filename=media.get("filename", ""),
    )
    path = _detector_path(NAME)
    _write_detector(
        path,
        {
            "name": NAME,
            "media_type": "audio",
            "text_query": "",
            "examples": [],
            "labelset": LabelSet([element]).to_dict(),
        },
    )
    if register:
        register_detector(name=NAME, media_type="audio", num_training=1, created_by=OTHER, readers=readers)
    return stable_element_id(element), path


@pytest.fixture
def own_detector(client):
    """The caller's own detector, loaded and active, with media 2 good and 3 bad.

    The save route writes the *active* votes over the named detector, so a
    stranger's save is the caller training their own detector and naming
    someone else's.
    """
    res = client.post("/api/detectors/registry", json={"name": "Mine", "media_type": "audio", "text_query": "t"})
    assert res.status_code in (200, 201), res.get_data(as_text=True)
    detector_id = res.get_json()["detector"]["id"]
    load_detector_and_wait(client, detector_id)
    assert client.post("/api/medias/2/vote", json={"target": "good"}).status_code == 200
    assert client.post("/api/medias/3/vote", json={"target": "bad"}).status_code == 200
    flush_detector_writes()
    return detector_id


@pytest.fixture
def labels_file(tmp_path):
    """An import naming media 4 good."""
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({"labels": [{"md5": _media(4)["md5"], "label": "good"}]}), encoding="utf-8")
    return str(path)


def _call(client, route: str, method: str, path: str, element: str, labels_file: str):
    url = path.format(name=NAME, element=element)
    if route == "import-labels":
        return client.post(url, json={"filepath": labels_file})
    if route == "vote":
        return client.post(url, json={"target": "bad"})
    return getattr(client, method)(url)


def _labels(path: Path) -> dict[str, str]:
    """``{md5: label}`` as the detector file holds it."""
    flush_detector_writes()
    data = json.loads(path.read_text(encoding="utf-8"))
    return {el.md5: el.label for el in LabelSet.from_dict(data["labelset"]).elements}


@pytest.mark.parametrize(("route", "method", "path"), ROUTES, ids=[r[0] for r in ROUTES])
def test_a_stranger_is_refused_and_changes_nothing(client, own_detector, labels_file, route, method, path):
    element, file = _seed()
    before = file.read_bytes()
    entry_before = get_detector(own_detector)

    res = _call(client, route, method, path, element, labels_file)

    assert res.status_code == 403, res.get_data(as_text=True)
    assert res.get_json()["message"] == "You do not have access to this detector"
    flush_detector_writes()
    assert file.read_bytes() == before
    # The refusal comes before any side effect, the caller's own detector included.
    assert get_detector(own_detector) == entry_before


@pytest.mark.parametrize(("route", "method", "path"), ROUTES, ids=[r[0] for r in ROUTES])
def test_a_name_no_registry_entry_holds_is_not_found(client, own_detector, labels_file, route, method, path):
    """An orphan labelset file is not a detector: the registry owns every one (#5791)."""
    element, file = _seed(register=False)
    before = file.read_bytes()

    res = _call(client, route, method, path, element, labels_file)

    assert res.status_code == 404, res.get_data(as_text=True)
    flush_detector_writes()
    assert file.read_bytes() == before


class TestAReaderTrainsAsTheCreatorDoes:
    """Training takes access, not ownership, as on ``PUT /api/detectors/registry/<id>/examples``."""

    @pytest.fixture(autouse=True)
    def _shared(self):
        self.element, self.file = _seed(readers=["default"])

    def test_reads_the_labels(self, client):
        res = client.get(f"/api/detectors/{NAME}/labels-detail")
        assert res.status_code == 200, res.get_data(as_text=True)
        assert [el["id"] for el in res.get_json()["good"]] == [self.element]

    def test_sees_a_label_s_thumbnail(self, client):
        res = client.get(f"/api/detectors/{NAME}/labels/{self.element}/thumbnail")
        assert res.status_code == 200, res.get_data(as_text=True)
        assert res.mimetype == "image/png"

    def test_gets_past_the_access_check_to_a_label_s_preview(self, client):
        """The fixture's synthetic media has no file to stream, so the preview stops there, past the check."""
        res = client.get(f"/api/detectors/{NAME}/labels/{self.element}/preview")
        assert res.status_code == 404, res.get_data(as_text=True)
        assert res.get_json()["message"] == "Element media file unavailable"

    def test_votes(self, client):
        res = client.post(f"/api/detectors/{NAME}/labels/{self.element}/vote", json={"target": "bad"})
        assert res.status_code == 200, res.get_data(as_text=True)
        assert _labels(self.file) == {_media(1)["md5"]: "bad"}

    def test_imports(self, client, labels_file):
        res = client.post(f"/api/detectors/{NAME}/import-labels/server_json_file", json={"filepath": labels_file})
        assert res.status_code == 200, res.get_data(as_text=True)
        assert _labels(self.file)[_media(4)["md5"]] == "good"

    def test_saves(self, client, own_detector):
        res = client.post(f"/api/detectors/{NAME}/labels")
        assert res.status_code == 200, res.get_data(as_text=True)
        labels = _labels(self.file)
        assert labels[_media(2)["md5"]] == "good"
        assert labels[_media(3)["md5"]] == "bad"


def test_a_wildcard_reader_is_a_reader(client):
    """``readers: ["*"]`` shares the detector with everyone, here as on the registry routes."""
    _seed(readers=["*"])
    assert client.get(f"/api/detectors/{NAME}/labels-detail").status_code == 200
