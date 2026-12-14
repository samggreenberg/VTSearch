"""Detector-registry route that combines detectors into a new one.

Endpoints
---------
POST   /api/detectors/registry/combine                Combine two or more detectors into a new detector.
"""

from __future__ import annotations

import time

from flask_smorest import abort

from vtscore.detectors.store import _detector_path, _read_detector
from vtsearch.routes.detectors.registry._common import (
    _create_detector,
    _entry_or_404,
    _require_access,
    detectors_registry_bp,
)
from vtsearch.schemas.detectors import (
    DetectorRegistryCombineRequestSchema,
    DetectorRegistryCombineResponseSchema,
)


@detectors_registry_bp.route("/api/detectors/registry/combine", methods=["POST"])
@detectors_registry_bp.arguments(DetectorRegistryCombineRequestSchema)
@detectors_registry_bp.response(201, DetectorRegistryCombineResponseSchema)
@detectors_registry_bp.alt_response(400, description="Validation error (unsupported policy, mixed media types, etc.).")
@detectors_registry_bp.alt_response(403, description="The caller cannot access a source detector.")
@detectors_registry_bp.alt_response(404, description="A source detector, or its labelset file, was not found.")
@detectors_registry_bp.alt_response(409, description="A detector with the new name already exists.")
@detectors_registry_bp.alt_response(422, description="Combined labelset is empty after applying the conflict policy.")
def combine_detectors(body: dict):
    """Combine the labelsets of two or more detectors into a new detector.

    The sources are named by registry id, and the caller must be able to
    access each one (its creator, or a reader); the new detector is the
    caller's own.  All sources must share the same ``media_type``.  The new
    detector's labelset is the merge of all source labelsets, keyed by
    ``Origin`` (importer + params + origin_name) and falling back to ``md5``
    for legacy entries.  Per ``conflict_policy="drop"`` (the only supported
    policy today), any element key that appears with disagreeing labels across
    the sources is removed entirely.

    The combined detector is *purely a labelset entry*; no source's
    labelset-source binding carries over (it follows the deployment default,
    if any), and the threshold/head are computed later when the detector is
    activated against a dataset.  A received (read-only) detector may be a
    source: combine only ever creates a new detector.
    """
    from vtscore.datasets.labelset import LabelSet
    from vtscore.detectors.balance import BETA_KEY, stored_beta

    new_name = body["name"].strip()
    conflict_policy = body["conflict_policy"].strip()
    if not new_name:
        abort(400, message="name is required")
    if conflict_policy != "drop":
        abort(400, message=f"Unsupported conflict_policy: {conflict_policy!r}")

    names: list[str] = []
    sources: list[dict] = []
    for detector_id in body["detector_ids"]:
        entry = _entry_or_404(detector_id)
        _require_access(entry)
        name = entry.get("name", "")
        data = _read_detector(_detector_path(name))
        if data is None:
            abort(404, message=f"Detector '{name}' has no labelset file")
        names.append(name)
        sources.append(data)

    media_types = {s.get("media_type", "") for s in sources}
    if len(media_types) > 1:
        abort(400, message=f"All source detectors must share the same media_type; got {sorted(media_types)}")
    media_type = next(iter(media_types))
    if not media_type or media_type == "any":
        abort(400, message="Source detectors must have a specific media_type (not empty or 'any')")

    labelsets = [LabelSet.from_dict(s.get("labelset") or {}) for s in sources]
    merged = labelsets[0].merge(*labelsets[1:], conflict_policy=conflict_policy)
    if len(merged) == 0:
        abort(
            422,
            message=(
                f"Combined labelset is empty after applying conflict policy {conflict_policy!r}; nothing to save."
            ),
        )

    merged_examples = _merged_examples(sources)
    text_query = next((ex["value"] for ex in merged_examples if ex.get("type") == "text" and ex.get("value")), "")
    if not text_query:
        text_query = next((s["text_query"] for s in sources if s.get("text_query")), "")

    # Inherit the embedder type only when every source agrees on it; a
    # disagreement (or any source without one) leaves it empty, resolved at
    # first train against a dataset.
    source_types = {(s.get("embedder_type", "") or "") for s in sources}
    combined_type = next(iter(source_types)) if len(source_types) == 1 else ""
    # Likewise the balance (#4665): kept only when every source keeps the same
    # one.  Otherwise the combined detector keeps none and takes the user's
    # balance when it is loaded.  Not the user's balance either way, so it goes
    # on the JSON directly rather than through ``_create_detector``'s ``beta``.
    source_betas = {stored_beta(s) for s in sources}
    combined_beta = next(iter(source_betas)) if len(source_betas) == 1 else None

    new_data = {
        "name": new_name,
        "text_query": text_query,
        "media_example": "",
        "media_type": media_type,
        "examples": merged_examples,
        "created_at": time.time(),
        "embedder_type": combined_type,
        "labelset": merged.to_dict(),
        "combined_from": names,
    }
    if combined_beta is not None:
        new_data[BETA_KEY] = combined_beta

    entry = _create_detector(new_data)
    return {
        "ok": True,
        "detector": entry,
        "source_label_counts": [len(ls) for ls in labelsets],
    }


def _merged_examples(sources: list[dict]) -> list[dict]:
    """Every source's examples, in source order, each ``(type, value)`` once."""
    merged: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for s in sources:
        for ex in s.get("examples") or []:
            key = (ex.get("type", ""), ex.get("value", ""))
            if key in seen:
                continue
            seen.add(key)
            merged.append(ex)
    return merged
