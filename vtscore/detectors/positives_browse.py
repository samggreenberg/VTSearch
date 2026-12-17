"""Build an ephemeral browse context over a detector's positive labels.

VTSBrowse is a *dataset* browser: it projects a :class:`DatasetContext`'s
embedding matrix to 2-D and previews items from that context's ``medias``.
A trained detector, however, is a labelset whose positives can come from
**mixed sources** that aren't all present in any one loaded dataset — and
whose embedder is the detector's own, not whatever dataset happens to be
selected on the dashboard.

This module bridges the two by materialising the detector's positives as an
**in-memory, throwaway** :class:`DatasetContext`:

* each positive is origin-resolved to its file (read once for preview bytes),
* embedded with the *detector's* embedder (or reused from the loaded
  detector's cache when it's already in that space),
* and the resulting ``(embedding, media_bytes)`` media dicts are projected
  with the normal UMAP + hex-pyramid pipeline.

The whole context — vectors and bytes — lives only in process memory and is
never persisted (no ``pkl_path``), satisfying the "No Persisted Vectors"
rule. The browse stack then works unchanged: the canvas reads tiles and
previews via the standard ``/api/medias/<id>/...`` endpoints, resolving them
from this context's ``media_bytes``.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from vtscore.datasets.labelset import LabelSet
from vtscore.detectors.labelset_elements import stable_element_id
from vtscore.state.core import DatasetContext

#: ``dataset_id`` prefix for ephemeral detector-positives browse contexts.
#: The frontend keys off this to skip the dataset-registry check in the
#: browse route guard, to release the context when leaving the view, and to
#: send a tab whose context the server lost (a restart) back to the Dashboard.
DETPOS_PREFIX = "__detpos__"

#: Progress callback: ``(current, total, message)``.
ProgressCb = Callable[[int, int, str], None]


def detpos_dataset_id(detector_id: str) -> str:
    """The synthetic browse ``dataset_id`` for *detector_id*'s positives."""
    return f"{DETPOS_PREFIX}{detector_id}"


def _materialize_positive(
    elem,
    *,
    media_type: str,
    embedder_name: str,
    cached: np.ndarray | None,
) -> dict[str, Any] | None:
    """Resolve + embed one positive into a media dict, or ``None`` to skip it.

    Resolves the origin to its file once.  The unit's bytes power the preview
    (:func:`~vtscore.detectors.resolver.resolve_unit_payload`: the file's own,
    or the output a converter recipe rebuilds from it), and when no cached
    vector is supplied the same unit is embedded with *embedder_name*.
    """
    from vtscore.detectors.resolver import (
        _apply_clip_and_embed,
        _needs_clip_replay,
        embed_file,
        resolve_file_context,
        resolve_unit_payload,
    )

    emb = np.asarray(cached, dtype=np.float32) if cached is not None else None
    media_bytes: bytes | None = None
    origin = elem.origin or {}
    with resolve_file_context(elem.origin, elem.origin_name, elem.filename) as file_path:
        if file_path is not None and file_path.is_file():
            # The unit's own bytes, not the file's: a page a converter rendered
            # resolves to its PDF, which nothing can paint as an image.
            payload = resolve_unit_payload(file_path, origin)
            media_bytes = payload[0] if payload is not None else None
            if emb is None and media_bytes is not None:
                if _needs_clip_replay(origin.get("params", {}) or {}):
                    replayed = _apply_clip_and_embed(file_path, media_type, origin, embedder_name)
                    emb = replayed[0] if replayed is not None else None
                else:
                    emb = embed_file(file_path, media_type, embedder_name)

    if emb is None or media_bytes is None:
        return None
    return {
        "media_type": media_type,
        "embeddings": {embedder_name: np.asarray(emb, dtype=np.float32)},
        "media_bytes": media_bytes,
        "filename": elem.filename or elem.origin_name or "",
        "origin_name": elem.origin_name or "",
        "origin": elem.origin or {},
        "md5": elem.md5 or "",
        "embedder": embedder_name,
    }


def build_positives_browse_context(
    detector_data: dict[str, Any],
    dataset_id: str,
    *,
    embedder_name: str,
    cached_embeddings: dict[str, np.ndarray] | None = None,
    display_name: str = "",
    on_progress: ProgressCb | None = None,
) -> DatasetContext:
    """Build a ready-to-browse ephemeral context over the positives.

    *embedder_name* is the **detector's** embedder; every uncached positive is
    embedded with it, regardless of any loaded dataset. *cached_embeddings*
    (typically the loaded detector's ``label_embeddings``) is reused when it
    already holds a vector for an element built in that same space, so a
    detector loaded against its own dataset isn't re-embedded.

    Builds the UMAP projection + the media-type's pyramid (squares for
    browsable-thumbnail media, hexes otherwise) so the browse view finds a
    ready projection on arrival. Raises :class:`ValueError` when no positive
    could be resolved + embedded (nothing to browse).
    """
    media_type = detector_data.get("media_type", "") or ""
    labelset = LabelSet.from_dict(detector_data.get("labelset") or {})
    positives = [el for el in labelset.elements if el.label == "good"]

    medias: dict[int, dict[str, Any]] = {}
    total = len(positives)
    for idx, elem in enumerate(positives):
        if on_progress is not None:
            on_progress(idx, total, "Resolving positives…")
        cached = cached_embeddings.get(stable_element_id(elem)) if cached_embeddings is not None else None
        # An origin that can't be located or embedded simply won't appear on
        # the map — skipping keeps a partially-resolvable detector usable.
        media = _materialize_positive(
            elem,
            media_type=media_type,
            embedder_name=embedder_name,
            cached=cached,
        )
        if media is None:
            continue
        cid = len(medias)
        media["id"] = cid
        medias[cid] = media

    if not medias:
        raise ValueError("None of this detector's positive labels could be resolved and embedded — nothing to browse.")

    ctx = DatasetContext(dataset_id)
    ctx.medias = medias
    ctx.dataset_display_name = display_name or None

    # Project + tile up front so the browse view lands on a ready layout.
    from vtscore.embedding.matrix import get_embedding_matrix
    from vtscore.projection import (
        bin_shape_for_media_type,
        build_pyramid,
        fit_projection,
        resolve_projection_params,
    )
    from vtscore.projection.service import install_layout

    if on_progress is not None:
        on_progress(total, total, "Building projection…")
    sorted_ids, matrix = get_embedding_matrix(ctx, ctx.routed_embedder("score"))
    # Same knobs as every other Browse layout — this map is ephemeral, but a
    # positives map fit under different params than the dataset browse would
    # read as a different arrangement of the same items.
    params = resolve_projection_params(ctx)
    bin_shape = bin_shape_for_media_type(media_type)
    proj = fit_projection(
        matrix,
        sorted_ids,
        n_neighbors=params.n_neighbors,
        min_dist=params.min_dist,
        compact=params.compact,
        compress=params.compress,
        grid_shape=bin_shape,
        random_state=params.random_state,
    )
    pyr = build_pyramid(proj, bin_shape=bin_shape)
    install_layout(ctx, proj, pyr)
    return ctx
