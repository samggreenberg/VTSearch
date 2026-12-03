"""Which signs reach a Browse map: an image map carries none (#5741).

Image signposts are switched off at the source of every sign the serve path
resolves (:func:`vtscore.projection.signpost_serve.label_set_for`): a set the
labeling pipeline left on the context, one persisted beside the dataset, and
the ground-truth signs derived from ``/``-separated category paths.  The audio
twin of each case shows the same inputs still letter a map that may carry signs.
"""

from __future__ import annotations

import numpy as np

from vtscore.projection import Projection, RegionLabel, build_pyramid, make_label_set
from vtscore.projection.signpost_serve import label_set_for
from vtscore.state.core import DatasetContext

#: Two continents, four countries; two items per leaf, so no sign is pruned.
_PATHS = [
    "Europe/France/Paris",
    "Europe/France/Paris",
    "Europe/Italy/Rome",
    "Europe/Italy/Rome",
    "Asia/Japan/Tokyo",
    "Asia/Japan/Tokyo",
    "Asia/China/Beijing",
    "Asia/China/Beijing",
]


def _ctx(name: str, media_type: str, *, categories: bool = False) -> DatasetContext:
    ctx = DatasetContext(name)
    for cid, path in enumerate(_PATHS, start=1):
        ctx.medias[cid] = {"id": cid, "media_type": media_type, "category": path if categories else "flat"}
    return ctx


def _install(ctx: DatasetContext, pid: str = "serve-pid"):
    ids = sorted(ctx.medias)
    coords = np.random.default_rng(3).standard_normal((len(ids), 2)).astype(np.float32)
    proj = Projection(pid, ids, coords, "fake")
    pyr = build_pyramid(proj, bin_shape="square", n_levels=2)
    ctx._projection = proj
    ctx._pyramids = {"square": pyr}
    return proj, pyr


def _keyphrase_set(pid: str):
    return make_label_set(pid, [RegionLabel(level=0, x=0.0, y=0.0, text="cats", score=0.9, source="keyphrase")])


class TestGroundTruthSigns:
    def test_an_image_map_derives_no_signs_from_its_categories(self):
        ctx = _ctx("serve-gt-image", "image", categories=True)
        _proj, pyr = _install(ctx)
        assert label_set_for(ctx, pyr, subset=False) is None

    def test_an_audio_map_still_derives_them(self):
        ctx = _ctx("serve-gt-audio", "audio", categories=True)
        _proj, pyr = _install(ctx)
        built = label_set_for(ctx, pyr, subset=False)
        assert built is not None and built.labels
        assert {lab.text for lab in built.labels if lab.level == 0} == {"Europe", "Asia"}


class TestSignsLeftOnTheContext:
    def test_an_image_map_ignores_a_set_built_before_the_switch(self):
        ctx = _ctx("serve-ctx-image", "image")
        _proj, pyr = _install(ctx)
        ctx._region_labels = _keyphrase_set(pyr.projection_id)
        ctx._subset_region_labels = _keyphrase_set(pyr.projection_id)
        assert label_set_for(ctx, pyr, subset=False) is None
        assert label_set_for(ctx, pyr, subset=True) is None

    def test_an_audio_map_serves_it(self):
        ctx = _ctx("serve-ctx-audio", "audio")
        _proj, pyr = _install(ctx)
        ctx._region_labels = _keyphrase_set(pyr.projection_id)
        assert label_set_for(ctx, pyr, subset=False) is ctx._region_labels


class TestPersistedSigns:
    def test_an_image_map_never_reads_the_container(self, monkeypatch):
        """A set persisted by an earlier build is not even looked up."""
        from vtscore.projection import signpost_serve

        looked_up: list[str] = []
        monkeypatch.setattr(signpost_serve.store, "pkl_path_for", lambda dataset_id: looked_up.append(dataset_id))
        ctx = _ctx("serve-persisted-image", "image")
        _proj, pyr = _install(ctx)
        assert label_set_for(ctx, pyr, subset=False) is None
        assert looked_up == []
