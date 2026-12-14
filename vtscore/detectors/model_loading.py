"""Resolve a detector's scoring model, training it on demand if needed.

:func:`resolve_or_train_detector` is the cold-path counterpart to the
``DetectorContext.model`` fast path: given a detector id and (optionally) its
on-disk data plus a media snapshot, it returns the head + threshold to score
with, training from the detector's labelset when no live model exists.

This logic lived inline in ``vtsearch/routes/detectors/scoring.py`` until it
grew its own resolution/embedding/training branches; it has no Flask or
request-context dependency, so it belongs in the library tier where it can be
exercised directly.

The training itself is **not** re-implemented here.  It used to be - a
hand-rolled read of each label's image-level vector, an md5-only in-dataset
lookup, and one negative per Bad label - which quietly made the same labelset
mean a different detector depending on which entry point trained it
(issue #3544, the sibling of #3525 one path over).  Everything below the
resolution/progress plumbing now delegates to
:func:`~vtscore.detectors.labelset_training.train_from_labelset`, the same
entry point the detector-load and learned-sort paths use.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from vtscore.concurrency.progress import update_find_progress

if TYPE_CHECKING:
    from vtscore.datasets.labelset import LabelSet
    from vtscore.state.core import DetectorContext


def labelset_signature(labelset: "LabelSet | None") -> tuple | None:
    """The identity of the training labels in *labelset*, or ``None`` for none.

    Sorted ``(label, stable_element_id, region_box)`` triples: the three things
    about an element that change the head trained from it.  Metadata and
    provenance are left out because training never reads them.  The region box
    is in because a Good label's box decides which patch it pools to, so
    redrawing one changes the detector as surely as flipping a label.

    Stable across a JSON round-trip, so the signature of a labelset in memory
    equals the signature of the same labelset read back from the detector file.
    ``None`` in, ``None`` out: callers with no labelset (the raw-vote learned
    sort) get a signature that no labelset matches.
    """
    if labelset is None:
        return None
    from vtscore.detectors.labelset_elements import stable_element_id

    return tuple(
        sorted(
            (
                el.label,
                stable_element_id(el),
                tuple(float(v) for v in el.region_box) if el.region_box is not None else (),
            )
            for el in labelset.elements
        )
    )


def cached_head_is_current(det_ctx: "DetectorContext", labelset: "LabelSet", text_query: str | None = None) -> bool:
    """Whether *det_ctx* holds a head trained from exactly *labelset*.

    ``det_ctx.model`` is a cache, and nothing that changes a detector's labels
    drops it: a vote, clearing the votes, a dataset switch and the dashboard's
    saved-label review all leave it in place.  Only a learned sort replaces it.
    So Find would keep scoring with the head from the last learned sort, or the
    last Find, until the app restarted (issue #4204).  Each writer of
    ``det_ctx.model`` records the signature of the labels it trained from, and a
    consumer reuses the head only while *labelset* (the one it just read from
    the detector file) still has that signature.  This also rejects the head a
    background learned sort stores after newer votes have already landed.

    A trained head is also refused while *labelset* is under the label quota
    (#4643).  The Train view's learned sort trains one from any Good and Bad and
    stamps it with the same signature, and that head is the sort the user labels
    on, not a detector to hand out: a Find there trains the Goods' centroid
    instead.  The centroid itself is current whenever its signature is, so a
    label whose origin cannot be resolved does not retrain it on every pass.

    A typed query's head (#4758) is current while its signature is and it was
    built from *text_query*, the detector's query now (``None`` skips that
    check), and while its query has not missed on a patch space (#4800).  Any
    cached head is refused when the detector has a query and the
    head is the centroid: a centroid cached before the query was there, unless
    the query has missed on a patch space, where the centroid is what it gives
    (#4800, :func:`~vtscore.detectors.label_quota.query_missed`).  A
    trained head is refused, too, while that query still holds (#4736): the
    learned sort's head is cached from the quota on, but a Find there gives
    the query's set until :data:`~vtscore.detectors.label_quota.QUERY_HOLD_LABELS`.
    And where the detector's query is a prior for its head (#4859,
    :func:`~vtscore.detectors.query_head.typed_query_prior_applies`), a trained
    head is current only if it was fitted from that query: one the raw-vote path
    or an older query trained is refused.

    On face crops the ball (#5478, :func:`~vtscore.detectors.labelset_heads.face_ball_tier`)
    decides between the two at the detector's balance: from beta 1 up with two Goods a
    trained head is refused (a Find there gives the Goods' centroid cut by the ball), and
    below it a centroid past the quota is refused, so a balance change across 1 retrains
    (on face crops alone, an unresolved label then retrains the centroid each pass).  Both
    read the face space the head last trained in (``det_ctx.face_compat``, #5497).
    """
    from vtscore.detectors.centroid_head import centroid_line_rule, is_centroid_head, is_face_ball_rule
    from vtscore.detectors.labelset_heads import _centroid_beta, face_ball_tier
    from vtscore.detectors.label_quota import TIER_TRAINED, labelset_quota, query_holds, query_missed
    from vtscore.detectors.query_head import is_query_head, query_head_text, typed_query_prior_applies
    from vtscore.detectors.training_calibration import _patch_space_for
    from vtscore.training import svm_prior

    if det_ctx.model is None or det_ctx.model_labels_sig != labelset_signature(labelset):
        return False
    quota = labelset_quota(labelset)
    tier = face_ball_tier(quota.tier, det_ctx.media_type, _centroid_beta(det_ctx), quota.n_good, det_ctx.face_compat)
    missed = query_missed(quota.n_good, quota.n_bad, patch_space=_patch_space_for(det_ctx.embedder))
    if is_query_head(det_ctx.model):
        return (text_query is None or query_head_text(det_ctx.model) == text_query) and not missed
    if is_centroid_head(det_ctx.model):
        # Below the face crops' ball a centroid past the quota is the other head (#5478); elsewhere the
        # centroid is current with its signature, so an unresolved label does not retrain it every pass.
        return (not text_query or missed) and not (
            tier == TIER_TRAINED and is_face_ball_rule(centroid_line_rule(det_ctx.media_type, det_ctx.face_compat))
        )
    if text_query and query_holds(quota.n_good, quota.n_bad, patch_space=_patch_space_for(det_ctx.embedder)):
        return False
    if (
        text_query
        and svm_prior.QUERY_PRIOR_SCALE > 0
        and typed_query_prior_applies(det_ctx.embedder)
        and svm_prior.fitted_query_prior_text(det_ctx.model) != text_query
    ):
        return False
    return tier == TIER_TRAINED


def resolve_or_train_detector(
    detector_id: str,
    det_data: dict | None,
    media_type: str,
    snap: dict | None,
    *,
    progress_step: int = 2,
    progress_total_steps: int = 4,
    on_progress: Callable[..., None] | None = None,
    use_loaded_context: bool = True,
    ctx_sink: list | None = None,
) -> tuple[Any | None, float, dict | None]:
    """Return (head, threshold, diagnostic) for *detector_id*.

    Tries the loaded :class:`~vtscore.state.core.DetectorContext` first, when
    its head was trained from the labelset in *det_data*
    (:func:`cached_head_is_current`).  Falls back to training on demand from
    the detector's labelset via
    :func:`~vtscore.detectors.labelset_training.train_from_labelset`, which
    resolves each element (in-dataset by origin ▸ md5 ▸ name, else through its
    origin importer), pools a Good element's ``region_box`` down to the raw
    patch under it, floods a Bad element's patch rows as negatives, and
    calibrates per bag.  Returns ``(None, _, diag)`` when training is not
    possible; *diag* is
    :func:`~vtscore.detectors.labelset_matrix.labelset_resolution_report`.

    **The head this returns is a MaxPatch head on a patch dataset**, so its
    callers score it through the ordinary max-pooled
    :func:`~vtscore.detectors.training.scoring_rows_for_snap` geometry - the
    geometry they were already using against the whole-image head this replaced,
    which was the train/score mismatch #3544 was filed for.  On any dataset whose
    embedder produces no patch grid every bag holds one row and the whole path
    collapses to the historical single-vector behaviour.

    The balance is a pure cutoff knob: a change does **not** retrain or
    drop the head, it re-derives the threshold from the cached estimators.
    ``train_from_labelset`` passes the detector context down to
    :func:`~vtscore.detectors.training.train_and_threshold`, which caches them
    on it — without that cache a later balance change can't move the cutoff (it
    would silently no-op).

    *on_progress* receives the training progress (the
    :func:`~vtscore.concurrency.progress.update_find_progress` signature:
    ``status, message, current=, total=, step=, total_steps=``); ``None`` keeps
    the historical sink, the shared Find tracker.  A caller scoring off to the
    side of Find - the app's background AutoFind - passes its own task's sink so
    a cold train does not paint the Find bar, or leave it "running", behind a
    user who never asked for a Find.

    *use_loaded_context* ``False`` leaves a loaded detector's live
    :class:`~vtscore.state.core.DetectorContext` untouched: the head is trained
    on a throwaway context as if the detector were not loaded.  The live
    context's caches belong to the dataset the user is working in, so a scorer
    that runs unprompted against another dataset must neither invalidate them
    nor train into them.

    *ctx_sink*, when given, receives the detector context whose head and
    threshold are returned - the loaded one, or the throwaway a never-loaded
    detector trains on - so a caller can ask what the balance says about that
    threshold (:func:`vtscore.state.core.detector_balance_state`, #4247).  Nothing is appended when no head is returned.
    """
    report = on_progress if on_progress is not None else update_find_progress
    from vtscore.datasets.labelset import LabelSet
    from vtscore.detectors.dataset_sync import invalidate_detector_model_on_embedder_mismatch
    from vtscore.detectors.labelset_training import labelset_resolution_report, train_from_labelset
    from vtscore.embedding.binding import keying_embedder_for_snap
    from vtscore.state.core import DetectorContext, get_detector_context

    det_ctx = get_detector_context(detector_id) if use_loaded_context else None
    if det_ctx is not None:
        # Defense against H5: scoring AutoFind detectors iterates contexts
        # that aren't the active one, so the before_request hook can't
        # have invalidated their stale heads.  Drop them here so the next
        # branch trains fresh against the detector's primary.  The keying
        # marker returns the detector's primary when the active dataset can
        # supply it (so a valid cached model survives), else the dataset score
        # precedence (so a genuine mismatch invalidates).  See docs/ARCHITECTURE.md
        # → "Per-detector embedder type".
        snap_embedder = keying_embedder_for_snap(det_ctx, snap)
        invalidate_detector_model_on_embedder_mismatch(det_ctx, snap_embedder)
    from vtscore.detectors.query_head import detector_text_query, query_head_embedder, text_embedder_for_snap

    labelset = LabelSet.from_dict((det_data or {}).get("labelset") or {})
    # The typed query the detector was made from (#4758): until its labels give
    # a trained head, the detector is that query's own set.
    text_query = detector_text_query(det_data)
    # A typed query's head scores in the text slot it was built in; a dataset
    # whose text slot is another embedder needs it rebuilt.
    cached_space_ok = det_ctx is None or query_head_embedder(det_ctx.model) in (None, text_embedder_for_snap(snap))
    if det_ctx is not None and cached_space_ok and cached_head_is_current(det_ctx, labelset, text_query):
        if ctx_sink is not None:
            ctx_sink.append(det_ctx)
        return det_ctx.model, det_ctx.threshold, None

    if det_data is None:
        return None, 0.5, None

    if not labelset.elements and not text_query:
        return None, 0.5, None

    report(
        "running",
        "Training detector from labels…",
        current=0,
        total=0,
        step=progress_step,
        total_steps=progress_total_steps,
    )

    # A never-loaded detector (the AutoFind and portable-export cases) has no
    # context to train against, so it gets a throwaway one.  ``detector_id`` is
    # deliberately left empty on it: ``populate_label_embeddings`` ends by
    # calling ``record_detector_embedder`` to persist the space it embedded in,
    # and a scoring pass over a detector nobody loaded should not be what writes
    # that.  ``record_detector_embedder`` no-ops on an empty id.  The registry
    # id goes on ``label_cache_id`` instead, when *detector_id* is one (AutoFind
    # falls back to a name), so the pass reads and writes the detector's
    # on-disk label vectors.  A *loaded*
    # detector is handed its live context, exactly as the load path does: the
    # snapshot here is the active dataset, so the caches this populates are the
    # ones that context is supposed to hold, and the trained head lands on
    # ``det_ctx.model`` where the fast path above will find it next time.
    train_ctx = det_ctx
    if train_ctx is None:
        from vtscore.detectors.labelset_vector_cache import cache_id_for_registry_id

        train_ctx = DetectorContext(
            "",
            name=det_data.get("name", "") or "",
            media_type=media_type,
            embedder_type=det_data.get("embedder_type", "") or "",
            label_cache_id=cache_id_for_registry_id(detector_id),
        )
        # With no registry id to look it up by, the throwaway is handed the
        # balance its detector keeps (#4665), so the cut is drawn there.
        from vtscore.state import seed_detector_beta

        seed_detector_beta(train_ctx, det_data)

    def _on_label(_name: str, current: int, total: int) -> None:
        # Resolving a label that isn't in *snap* costs an importer fetch (plus a
        # ``patch_forward`` on a patch detector), so it is the phase of a cold
        # train that can run long.  The final element hands over to the fold
        # fitting, which is the other one.
        done = current >= total
        report(
            "running",
            "Cross-calibrating threshold…" if done else f"Resolving {total} label origins…",
            current=current,
            total=total,
            step=progress_step,
            total_steps=progress_total_steps,
        )

    if train_from_labelset(
        train_ctx, labelset, media_type=media_type, snap=snap, on_progress=_on_label, text_query=text_query
    ):
        if ctx_sink is not None:
            ctx_sink.append(train_ctx)
        return train_ctx.model, train_ctx.threshold, None

    return None, 0.5, labelset_resolution_report(train_ctx, labelset, media_type=media_type, snap=snap)
