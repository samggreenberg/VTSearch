"""Borrow a label's stored vectors from the other loaded datasets.

A detector's labels usually come from the dataset it was trained on (its
registry entry's ``trained_on``), and while that dataset is loaded its medias
already hold the labels' vectors.  The labelset tier looks a label up in the
dataset being scored first.  When the label is not there,
:class:`LoadedDatasetBorrow` looks for it in every other loaded dataset, before
the origin path fetches the label's file through its importer and embeds it.

Borrowing changes when a vector is computed, never what it is: each read below
is the same read the in-dataset path makes on the dataset being scored, so a
borrowed label trains exactly as it would if its dataset were the one being
scored.  Where that read cannot give what the origin path would (a boxed label
on a patch detector whose borrowed media has no usable grid), nothing is
borrowed and the origin path runs, as it did before borrowing existed.

**The gate is the concrete embedder name**, never the embedder type: a vector is
borrowed only from ``media["embeddings"][embedder_name]``, and a ``patch_grid``
or ``local_features`` only from a media whose patch or structural slot is that
embedder.  Two embedders of one type (``siglip`` and ``clip``) never lend to each
other, and on a multi-embedder dataset a detector locked to the text space never
reads the patch embedder's grid.

Other datasets are read through the discipline the scored dataset is read
through: a shallow snapshot of ``medias`` taken under ``_state_lock``, never the
live dict, resolved through the context's revision-keyed origin / md5 / name
lookups (:func:`~vtscore.state.media_lookup.cached_media_lookups`).  Nothing is
indexed or snapshotted until a label misses the scored dataset, so a pass whose
labels all resolve there costs nothing extra.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from vtscore.datasets.labelset import LabeledElement
from vtscore.embedding.binding import derive_binding_from_names
from vtscore.embedding.media_vectors import media_embedder_names, media_embedding

Lookups = tuple[dict[str, list[int]], dict[str, list[int]], dict[str, list[int]]]


def _slots(media: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    """*media*'s ``(text, patch, structural)`` slots, as the scorer derives them."""
    return derive_binding_from_names(media_embedder_names(media))


class _LoadedDataset:
    """One loaded dataset, indexed and snapshotted the first time a label needs it.

    The lookups and the snapshot are pinned to one ``media_revision``.  A
    dataset that changes in between (a reload, a re-embed) lends nothing for the
    rest of the pass, and the origin path covers its labels.
    """

    __slots__ = ("_ctx", "_lookups", "_revision", "_snap")

    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        self._revision: int | None = None
        self._lookups: Lookups | None = None
        self._snap: dict[int, dict[str, Any]] | None = None

    def media_for(self, elem: LabeledElement) -> dict[str, Any] | None:
        """The media *elem* resolves to in this dataset, or ``None``."""
        from vtscore.detectors.labelset_elements import resolve_current_dataset_cid

        lookups = self._index()
        if lookups is None:
            return None
        cid = resolve_current_dataset_cid(elem, lookups)
        if cid is None:
            return None
        return self._snapshot().get(cid)

    def _index(self) -> Lookups | None:
        from vtscore.state import _state_lock, cached_media_lookups

        if self._revision is None:
            with _state_lock:
                revision = self._ctx.media_revision
            lookups = cached_media_lookups(self._ctx)
            with _state_lock:
                changed = self._ctx.media_revision != revision
            # A revision that moved while indexing leaves ``_lookups`` unset,
            # so the dataset lends nothing this pass.
            self._revision = revision
            self._lookups = None if changed else lookups
        return self._lookups

    def _snapshot(self) -> dict[int, dict[str, Any]]:
        from vtscore.state import _state_lock

        if self._snap is None:
            with _state_lock:
                same = self._ctx.media_revision == self._revision
                self._snap = dict(self._ctx.medias) if same else {}
        return self._snap


def _loaded_datasets(detector_id: str) -> list[_LoadedDataset]:
    """Every loaded dataset, the detector's ``trained_on`` datasets first."""
    from vtscore.state import get_context, list_loaded_dataset_ids

    loaded = list_loaded_dataset_ids()
    preferred = [d for d in _trained_on(detector_id) if d in loaded]
    order = preferred + [d for d in loaded if d not in preferred]
    return [_LoadedDataset(ctx) for ctx in map(get_context, order) if ctx is not None]


def _trained_on(detector_id: str) -> list[str]:
    """The registry's ``trained_on`` for *detector_id*, or ``[]`` when it is not a registry id."""
    if not detector_id:
        return []
    from vtscore.detectors.registry import get_detector

    entry = get_detector(detector_id)
    return list(entry.get("trained_on") or []) if entry else []


class LoadedDatasetBorrow:
    """One labelset pass's view of the loaded datasets a label may borrow from.

    *embedder_name* is the pass's keying embedder
    (:func:`~vtscore.embedding.binding.keying_embedder_for_snap`); with none,
    nothing is borrowed, because there is no space to check a vector against.
    *detector_id* is the registry id when the caller has one: its
    ``trained_on`` datasets are tried first, as the likeliest to hold the
    labels.  Any other id (a CLI context's name, a throwaway context's ``""``)
    tries the loaded datasets in registry order.
    """

    def __init__(self, embedder_name: str, *, detector_id: str = "") -> None:
        self.embedder_name = embedder_name
        self._detector_id = detector_id
        self._datasets: list[_LoadedDataset] | None = None

    def medias(self, elem: LabeledElement) -> Iterator[dict[str, Any]]:
        """The loaded medias *elem* resolves to that hold a vector from this embedder."""
        if not self.embedder_name:
            return
        if self._datasets is None:
            self._datasets = _loaded_datasets(self._detector_id)
        for dataset in self._datasets:
            media = dataset.media_for(elem)
            if media is not None and media_embedding(media, self.embedder_name) is not None:
                yield media

    def _grid_in_space(self, media: dict[str, Any]) -> bool:
        """Whether *media*'s ``patch_grid`` lives in this embedder's space.

        The grid is the patch slot's, so the slot must be this embedder.  The
        dimension check also refuses a grid caught mid re-embed, whose vector
        and grid would otherwise come from two models.
        """
        grid = media.get("patch_grid")
        if grid is None or _slots(media)[1] != self.embedder_name:
            return False
        vec = np.asarray(media_embedding(media, self.embedder_name))
        return np.shape(grid)[-1] == vec.shape[-1]

    def training_vector(self, elem: LabeledElement, *, patch_capable: bool) -> np.ndarray | None:
        """*elem*'s training vector from a loaded dataset, or ``None``.

        The in-dataset read of
        :func:`~vtscore.detectors.labelset_embeddings._resolve_uncached_embedding`:
        the raw patch under the element's ``region_box`` when the detector
        scores in a patch space (*patch_capable*), else the media's vector.  A
        boxed label on a patch detector is borrowed only from a media whose grid
        is in this space and yields a patch; the image-level vector the scored
        dataset falls back to is worse than the patch the origin path pools.

        The vector is final for the element's own box: pooled under it, or, on
        a detector with no patch space, from a space where a box has no use.
        """
        from vtscore.detectors.training import pool_box_from_media

        box = elem.region_box
        for media in self.medias(elem):
            if patch_capable and box is not None:
                pooled = pool_box_from_media(media, box) if self._grid_in_space(media) else None
                if pooled is None:
                    continue
                return np.asarray(pooled)
            return np.asarray(media_embedding(media, self.embedder_name))
        return None

    def score_rows(self, elem: LabeledElement) -> list[np.ndarray] | None:
        """*elem*'s MaxPatch score-row stack from a loaded dataset, or ``None``.

        The in-dataset read of
        :func:`~vtscore.detectors.labelset_embeddings._resolve_score_rows`
        (:func:`~vtscore.embedding.matrix.media_score_rows`), taken only from a
        media whose grid is in this space.  The caller reaches it only for a
        patch-capable detector.
        """
        from vtscore.embedding.matrix import media_score_rows

        for media in self.medias(elem):
            if not self._grid_in_space(media):
                continue
            rows = media_score_rows(media, self.embedder_name)
            if rows is not None:
                return list(rows)
        return None

    def local_features(self, elem: LabeledElement) -> Any | None:
        """*elem*'s :class:`~vtscore.media.structural.StructuralFeatures` from a loaded dataset, or ``None``.

        The in-dataset read of
        :func:`~vtscore.detectors.labelset_structural._resolve_uncached_local_features`,
        taken only from a media whose structural slot is this embedder (the
        embedder that detected its features).
        """
        from vtscore.media.structural import StructuralFeatures

        for media in self.medias(elem):
            if _slots(media)[2] != self.embedder_name:
                continue
            feats = media.get("local_features")
            if isinstance(feats, StructuralFeatures) and feats.count > 0:
                return feats
        return None
