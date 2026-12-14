"""The blueprint every detector-registry route module registers on, and the helpers they share.

The registry is the only API that creates, renames or deletes a detector, and
the labelset files under ``data/detectors/`` are its private persistence
(#5791).  So the invariants a detector lives by are kept here, once:

* :func:`_create_detector` is how every create route (register, seed from a
  label importer, combine) writes the new labelset file and the registry entry
  that mirrors it, after :func:`_abort_if_name_taken`, which also guards the
  rename.
* :func:`_entry_or_404`, :func:`_require_access` and :func:`_require_owner`
  are the lookup and the two access rules: reading or training a detector
  takes access (its creator, or a reader), renaming or deleting it takes its
  creator.
* :func:`_creation_beta` is how a create route reads the balance a new
  detector starts at.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask_smorest import Blueprint, abort

from vtsearch.auth import get_current_user

detectors_registry_bp = Blueprint(
    "detectors_registry",
    __name__,
    description="Create, combine, load, unload, rename, delete, and toggle AutoFind on detectors.",
)


def _entry_or_404(detector_id: str) -> dict[str, Any]:
    """The registry entry *detector_id* names; 404 when there is none."""
    from vtscore.detectors.registry import get_detector  # noqa: PLC0415

    entry = get_detector(detector_id)
    if entry is None:
        abort(404, message="Detector not found")
    return entry


def _require_access(entry: dict[str, Any]) -> None:
    """403 unless the calling user may read *entry*'s detector: its creator, or one of its readers."""
    from vtscore.detectors.registry import can_user_access_detector  # noqa: PLC0415

    if not can_user_access_detector(entry["id"], get_current_user()):
        abort(403, message="You do not have access to this detector")


def _require_owner(entry: dict[str, Any], action: str) -> None:
    """403 unless the calling user created *entry*'s detector; *action* finishes "Only the detector creator can ..."."""
    from vtscore.detectors.registry import is_detector_owner  # noqa: PLC0415

    if not is_detector_owner(entry["id"], get_current_user()):
        abort(403, message=f"Only the detector creator can {action}")


def _abort_if_name_taken(name: str, *, own_path: Path | None = None, exclude_id: str = "") -> None:
    """Abort 409 when *name* would collide with an existing detector.

    Two detectors collide as soon as their names resolve to the same labelset
    file: ``_slug`` lowercases and strips punctuation, so "My Cat" and "my cat"
    share one ``data/detectors/*.json``.  Sharing a file is never benign —
    whichever detector writes last destroys the other's labelset, and deleting
    either one unlinks the file out from under the survivor.

    Both halves are checked because either can outlive the other: the on-disk
    labelset file (an orphan left by an older build, whose ``/api/detectors``
    create wrote a file and no registry entry) and the registry entries (an
    entry whose file was deleted still owns the name).

    Args:
        name: The proposed detector name.
        own_path: The labelset path the caller already owns, if any.  A rename
            that only re-spells its own name ("My Cat" -> "my cat") resolves to
            this same path and is allowed through.
        exclude_id: Registry id to skip, so a rename doesn't collide with itself.
    """
    from vtscore.detectors.registry import detector_name_taken

    if detector_name_taken(name, own_path=own_path, exclude_id=exclude_id):
        abort(409, message=f"A detector named '{name}' already exists")


def _creation_beta(raw) -> float | None:
    """The balance a new detector is created at (#4665), or ``None`` when the request names none.

    Validated by the same ``settings.validate_beta`` the Threshold control's
    ``POST /api/balance`` uses, so the two cannot disagree about the range;
    an unparseable value is a 400, a boolean included, as there.  A
    form-encoded create (a label importer with a file field) sends it as a
    string, and an empty one means none.
    """
    from vtsearch import settings  # noqa: PLC0415

    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, bool):
        abort(400, message="beta: must be a number")
    try:
        return float(settings.validate_beta(raw))
    except (TypeError, ValueError) as exc:
        abort(400, message=f"beta: {exc}")


def _create_detector(
    detector_data: dict[str, Any],
    *,
    beta: float | None = None,
    imported: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a new detector's labelset file and register it; return the new registry entry.

    The one way a route creates a detector, so a detector never exists as a
    file with no entry (invisible to every listing, yet holding its name) or
    an entry with no owner.  The name is checked here, right before the write,
    whatever the route checked earlier: a create that ran an importer first may
    have lost the name in the meantime.  The entry mirrors the file - its name,
    media type, query, examples, embedder type and label count - and is owned
    by the calling user.

    Args:
        detector_data: The detector JSON to write; ``name`` and ``media_type``
            are required, and ``labelset`` holds its labels.
        beta: The balance the request named (:func:`_creation_beta`), kept on
            the detector and as the user's balance; ``None`` keeps none.  Set
            only once the name is known to be free, so a refused create changes
            no setting.
        imported: The label import that seeded the detector, for its Stats
            window (#5334); ``None`` for a detector made any other way.
    """
    from vtscore.detectors.registry import register_detector  # noqa: PLC0415
    from vtscore.detectors.store import _detector_path, _write_detector  # noqa: PLC0415

    name = detector_data["name"]
    _abort_if_name_taken(name)
    _keep_creation_beta(detector_data, beta)
    _write_detector(_detector_path(name), detector_data)
    return register_detector(
        name=name,
        media_type=detector_data["media_type"],
        num_training=len((detector_data.get("labelset") or {}).get("labels") or []),
        text_query=detector_data.get("text_query", ""),
        media_example=detector_data.get("media_example", ""),
        examples=detector_data.get("examples") or [],
        embedder_type=detector_data.get("embedder_type", ""),
        created_by=get_current_user(),
        imported=imported,
    )


def _keep_creation_beta(detector_data: dict, beta: float | None) -> None:
    """Keep *beta* on a new detector's JSON, and as the user's balance (their last pick, #4665).

    The user's balance is what the next New Detector form starts on and what a
    detector that keeps none takes.  With no *beta* the detector keeps none,
    and takes the user's balance when it is loaded.
    """
    from vtscore.detectors.balance import BETA_KEY  # noqa: PLC0415
    from vtsearch import settings  # noqa: PLC0415

    if beta is None:
        return
    detector_data[BETA_KEY] = beta
    settings.set_beta(beta)
