"""Tests for combining detectors via labelset merge.

Covers both the underlying ``LabelSet.merge`` helper and the
``POST /api/detectors/registry/combine`` endpoint.
"""

from __future__ import annotations

import shutil

import pytest

from vtscore.datasets.labelset import LabeledElement, LabelSet
from vtsearch.settings import get_detectors_dir


@pytest.fixture(autouse=True)
def clean_detectors_dir():
    tm_dir = get_detectors_dir()
    if tm_dir.is_dir():
        shutil.rmtree(tm_dir)
    yield
    tm_dir = get_detectors_dir()
    if tm_dir.is_dir():
        shutil.rmtree(tm_dir)


def _el(md5, label, *, importer="server_folder", path="/data", name="", metadata=None):
    """Build a LabeledElement with a fully-populated origin."""
    origin = {"importer": importer, "params": {"path": path}}
    return LabeledElement(
        md5=md5,
        label=label,
        origin=origin,
        origin_name=name or md5,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# LabelSet.merge: direct unit tests
# ---------------------------------------------------------------------------


class TestLabelSetMerge:
    def test_merge_disjoint_origins(self):
        a = LabelSet([_el("aa", "good", path="/A", name="a1")])
        b = LabelSet([_el("bb", "bad", path="/B", name="b1")])
        merged = a.merge(b)
        assert len(merged) == 2
        labels = {(e.md5, e.label) for e in merged}
        assert labels == {("aa", "good"), ("bb", "bad")}

    def test_merge_dedupes_same_origin_same_label(self):
        e1 = _el("xx", "good", path="/A", name="same")
        e2 = _el("xx", "good", path="/A", name="same")
        merged = LabelSet([e1]).merge(LabelSet([e2]))
        assert len(merged) == 1
        assert merged.elements[0].label == "good"

    def test_merge_drops_conflicting_origins(self):
        e_good = _el("xx", "good", path="/A", name="same")
        e_bad = _el("xx", "bad", path="/A", name="same")
        e_other = _el("yy", "good", path="/A", name="other")
        merged = LabelSet([e_good, e_other]).merge(LabelSet([e_bad]))
        keys = {(e.md5, e.label) for e in merged}
        assert keys == {("yy", "good")}

    def test_merge_falls_back_to_md5_for_legacy_no_origin(self):
        # Two legacy entries with no origin but same md5 + label dedupe;
        # if labels disagree they drop.
        legacy_good = LabeledElement(md5="aa", label="good")
        legacy_good_2 = LabeledElement(md5="aa", label="good")
        legacy_bad = LabeledElement(md5="bb", label="bad")
        legacy_bad_conflict = LabeledElement(md5="bb", label="good")

        merged = LabelSet([legacy_good, legacy_bad]).merge(LabelSet([legacy_good_2, legacy_bad_conflict]))
        keys = [(e.md5, e.label) for e in merged]
        assert keys == [("aa", "good")]  # bb dropped on conflict

    def test_merge_drops_elements_with_neither_origin_nor_md5(self):
        ghost = LabeledElement(md5="", label="good", origin=None)
        real = _el("aa", "good")
        merged = LabelSet([ghost]).merge(LabelSet([real]))
        assert len(merged) == 1
        assert merged.elements[0].md5 == "aa"

    def test_merge_shallow_merges_metadata_later_wins(self):
        e1 = _el("xx", "good", metadata={"src": "A", "shared": 1})
        e2 = _el("xx", "good", metadata={"shared": 2, "extra": "B"})
        merged = LabelSet([e1]).merge(LabelSet([e2]))
        assert len(merged) == 1
        assert merged.elements[0].metadata == {"src": "A", "shared": 2, "extra": "B"}

    def test_merge_distinguishes_by_origin_name_within_same_origin(self):
        # Same importer+params but different origin_name → distinct elements.
        a = _el("a1", "good", path="/A", name="file_1.wav")
        b = _el("a2", "bad", path="/A", name="file_2.wav")
        merged = LabelSet([a]).merge(LabelSet([b]))
        assert len(merged) == 2

    def test_merge_preserves_first_seen_order(self):
        a = _el("aa", "good", name="a")
        b = _el("bb", "good", name="b")
        c = _el("cc", "good", name="c")
        merged = LabelSet([a, b]).merge(LabelSet([c, a]))  # a duplicated
        assert [e.origin_name for e in merged] == ["a", "b", "c"]

    def test_merge_rejects_unknown_conflict_policy(self):
        with pytest.raises(ValueError):
            LabelSet([]).merge(LabelSet([]), conflict_policy="majority")

    def test_merge_three_way_conflict_drops_all_disputed(self):
        a = _el("xx", "good")
        b = _el("xx", "good")
        c = _el("xx", "bad")
        merged = LabelSet([a]).merge(LabelSet([b]), LabelSet([c]))
        assert len(merged) == 0


# ---------------------------------------------------------------------------
# POST /api/detectors/registry/combine endpoint
# ---------------------------------------------------------------------------


def _create_model(client, name, *, media_type="audio", text_query="q") -> str:
    """Create a detector through the registry; return its id."""
    res = client.post(
        "/api/detectors/registry",
        json={"name": name, "media_type": media_type, "text_query": text_query},
    )
    assert res.status_code == 201, res.get_json()
    return res.get_json()["detector"]["id"]


def _save_labelset(client, name, labelset_dict):
    """Directly write a labelset onto an existing detector on disk."""
    from vtscore.detectors.store import _detector_path, _read_detector, _write_detector

    p = _detector_path(name)
    data = _read_detector(p)
    assert data is not None
    data["labelset"] = labelset_dict
    _write_detector(p, data)


def _combine(client, detector_ids, name="Combined", **extra):
    return client.post(
        "/api/detectors/registry/combine",
        json={"detector_ids": list(detector_ids), "name": name, **extra},
    )


class TestCombineEndpointValidation:
    def test_missing_detector_ids(self, client):
        # ``detector_ids`` is required by the combine schema → 422 with the
        # standard flask-smorest envelope (``errors`` per-field).
        res = client.post("/api/detectors/registry/combine", json={"name": "X"})
        assert res.status_code == 422
        assert "detector_ids" in res.get_json()["errors"]["json"]

    def test_only_one_source(self, client):
        # ``detector_ids`` requires at least 2 entries (schema length validator) → 422.
        a = _create_model(client, "A")
        assert _combine(client, [a], "X").status_code == 422

    def test_missing_name(self, client):
        # ``name`` is required by the schema → 422.
        res = client.post("/api/detectors/registry/combine", json={"detector_ids": ["a", "b"]})
        assert res.status_code == 422
        assert "name" in res.get_json()["errors"]["json"]

    def test_blank_name(self, client):
        a = _create_model(client, "A")
        b = _create_model(client, "B")
        assert _combine(client, [a, b], "   ").status_code == 400

    def test_unknown_source_model(self, client):
        a = _create_model(client, "A")
        assert _combine(client, [a, "nope"], "X").status_code == 404

    def test_a_source_the_caller_cannot_access(self, client, monkeypatch):
        """#5791: combine reads every source's labels, so it takes access to every source."""
        from vtscore.detectors.registry import update_detector

        a = _create_model(client, "A")
        b = _create_model(client, "B")
        ls = LabelSet([_el("aa", "good")]).to_dict()
        _save_labelset(client, "A", ls)
        _save_labelset(client, "B", ls)
        update_detector(a, readers=["*"])  # A is shared; B stays private to its creator
        monkeypatch.setattr("vtsearch.routes.detectors.registry._common.get_current_user", lambda: "mallory")
        res = _combine(client, [a, b], "Stolen")
        assert res.status_code == 403
        assert not (get_detectors_dir() / "stolen.json").exists()

    def test_media_type_mismatch(self, client):
        a = _create_model(client, "A", media_type="audio")
        b = _create_model(client, "B", media_type="image")
        res = _combine(client, [a, b], "X")
        # Cross-source media-type check runs in the handler → 400 with
        # the standard error envelope (``message``).
        assert res.status_code == 400
        assert "media_type" in res.get_json()["message"]

    def test_new_name_collision(self, client):
        a = _create_model(client, "A")
        b = _create_model(client, "B")
        _create_model(client, "X")  # already exists
        # Give A and B at least one matching label so the merge isn't empty.
        ls = LabelSet([_el("aa", "good")]).to_dict()
        _save_labelset(client, "A", ls)
        _save_labelset(client, "B", ls)
        assert _combine(client, [a, b], "X").status_code == 409

    def test_new_name_collision_is_by_slug(self, client):
        """ "x" and "X" share one labelset file, so they collide, as on every other create."""
        a = _create_model(client, "A")
        b = _create_model(client, "B")
        _create_model(client, "X")
        ls = LabelSet([_el("aa", "good")]).to_dict()
        _save_labelset(client, "A", ls)
        _save_labelset(client, "B", ls)
        assert _combine(client, [a, b], "x").status_code == 409

    def test_unsupported_conflict_policy(self, client):
        a = _create_model(client, "A")
        b = _create_model(client, "B")
        assert _combine(client, [a, b], "X", conflict_policy="majority").status_code == 400

    def test_empty_after_merge_rejected(self, client):
        a = _create_model(client, "A")
        b = _create_model(client, "B")
        _save_labelset(client, "A", LabelSet([_el("aa", "good")]).to_dict())
        _save_labelset(client, "B", LabelSet([_el("aa", "bad")]).to_dict())
        res = _combine(client, [a, b], "X")
        # Handler emits 422 via ``abort(422, message=...)`` → standard
        # error envelope with ``message``.
        assert res.status_code == 422
        assert "empty" in res.get_json()["message"].lower()


class TestCombineEndpointSuccess:
    def test_combine_disjoint_labelsets(self, client):
        a = _create_model(client, "A", text_query="alpha")
        b = _create_model(client, "B", text_query="beta")
        _save_labelset(
            client,
            "A",
            LabelSet([_el("aa", "good", name="a1"), _el("bb", "bad", name="b1")]).to_dict(),
        )
        _save_labelset(
            client,
            "B",
            LabelSet([_el("cc", "good", name="c1")]).to_dict(),
        )

        res = _combine(client, [a, b])
        assert res.status_code == 201
        body = res.get_json()
        assert body["ok"] is True
        assert body["detector"]["name"] == "Combined"
        assert body["detector"]["num_training"] == 3
        assert body["detector"]["media_type"] == "audio"
        assert body["source_label_counts"] == [2, 1]

    def test_combine_persists_combined_model(self, client):
        a = _create_model(client, "A", text_query="alpha")
        b = _create_model(client, "B", text_query="beta")
        _save_labelset(client, "A", LabelSet([_el("aa", "good")]).to_dict())
        _save_labelset(client, "B", LabelSet([_el("bb", "good")]).to_dict())

        combined_id = _combine(client, [a, b]).get_json()["detector"]["id"]

        got = client.get(f"/api/detectors/registry/{combined_id}").get_json()
        assert got["name"] == "Combined"
        assert got["combined_from"] == ["A", "B"]
        assert len(got["labelset"]["labels"]) == 2
        # Should NOT inherit any labelset_source from sources.
        assert "labelset_source" not in got

    def test_combine_registers_the_combined_detector(self, client):
        """The Dashboard lists the registry, not the detectors folder.

        A combined detector written to disk without a registry entry never
        appeared anywhere in the app.
        """
        a = _create_model(client, "A", text_query="alpha")
        b = _create_model(client, "B", text_query="beta")
        _save_labelset(client, "A", LabelSet([_el("aa", "good"), _el("cc", "bad")]).to_dict())
        _save_labelset(client, "B", LabelSet([_el("bb", "good")]).to_dict())

        assert _combine(client, [a, b]).status_code == 201

        rows = [d for d in client.get("/api/detectors/registry").get_json()["detectors"] if d["name"] == "Combined"]
        assert len(rows) == 1
        assert rows[0]["media_type"] == "audio"
        assert rows[0]["num_training"] == 3
        assert rows[0]["text_query"] == "alpha"
        assert rows[0]["is_owner"] is True

    def test_a_reader_combines_into_a_detector_of_their_own(self, client, monkeypatch):
        from vtscore.detectors.registry import get_detector, update_detector

        a = _create_model(client, "A")
        b = _create_model(client, "B")
        _save_labelset(client, "A", LabelSet([_el("aa", "good")]).to_dict())
        _save_labelset(client, "B", LabelSet([_el("bb", "good")]).to_dict())
        update_detector(a, readers=["bob"])
        update_detector(b, readers=["*"])
        monkeypatch.setattr("vtsearch.routes.detectors.registry._common.get_current_user", lambda: "bob")

        res = _combine(client, [a, b], "Bob's")
        assert res.status_code == 201, res.get_data(as_text=True)
        entry = get_detector(res.get_json()["detector"]["id"])
        assert entry is not None and entry["created_by"] == "bob"

    def test_combine_drops_conflicts_keeps_agreements(self, client):
        a = _create_model(client, "A")
        b = _create_model(client, "B")
        _save_labelset(
            client,
            "A",
            LabelSet([_el("agree", "good"), _el("conflict", "good")]).to_dict(),
        )
        _save_labelset(
            client,
            "B",
            LabelSet([_el("agree", "good"), _el("conflict", "bad")]).to_dict(),
        )
        res = _combine(client, [a, b])
        assert res.status_code == 201
        assert res.get_json()["detector"]["num_training"] == 1

    def test_combine_dedupes_examples(self, client):
        a = _create_model(client, "A", text_query="dog barking")
        b = _create_model(client, "B", text_query="dog barking")  # same text_query
        _save_labelset(client, "A", LabelSet([_el("aa", "good")]).to_dict())
        _save_labelset(client, "B", LabelSet([_el("bb", "good")]).to_dict())

        body = _combine(client, [a, b]).get_json()
        # Both source models auto-created an example for their text_query.
        # Dedup should collapse the duplicates.
        assert body["detector"]["examples"] == [{"type": "text", "value": "dog barking"}]

    def test_combine_three_models(self, client):
        a = _create_model(client, "A")
        b = _create_model(client, "B")
        c = _create_model(client, "C")
        _save_labelset(client, "A", LabelSet([_el("aa", "good")]).to_dict())
        _save_labelset(client, "B", LabelSet([_el("bb", "good")]).to_dict())
        _save_labelset(client, "C", LabelSet([_el("cc", "bad")]).to_dict())

        res = _combine(client, [a, b, c])
        assert res.status_code == 201
        assert res.get_json()["detector"]["num_training"] == 3
        assert res.get_json()["source_label_counts"] == [1, 1, 1]
