"""Blueprint for server media file management and example-sort routes.

Built on ``flask_smorest`` so the JSON-shaped routes appear in the
``/api/openapi.json`` spec.

The thumbnail GET route serves binary bytes (or an error JSON) and only
declares its ``alt_response`` error codes; the success body is not
described. The upload POST route is multipart; its body is left
undescribed (no ``arguments`` decorator) but the success body is
declared via ``response``.
"""

import io
from pathlib import Path

from flask import request, send_file
from flask_smorest import Blueprint, abort
from werkzeug.exceptions import HTTPException

from vtscore.config import DATA_DIR
from vtsearch.routes._http import format_exception_detail
from vtsearch.routes._media_response import image_thumbnail_response
from vtsearch.routes._sort_window import windowed_sort_response
from vtsearch.schemas.media import (
    ExampleSortByIdRequestSchema,
    ExampleSortOriginRequestSchema,
    ExampleSortResponseSchema,
    ExampleSortServerRequestSchema,
    ServerMediaFaceHardViewResponseSchema,
    ServerMediaFromMediaIdRequestSchema,
    ServerMediaListResponseSchema,
    ServerMediaUploadResponseSchema,
)
from vtsearch.state import get_media, snapshot_medias

media_server_bp = Blueprint(
    "media_server",
    __name__,
    description="Server-side example media files and example-sort routes.",
)


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff"}
_AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac"}
_VIDEO_EXTS = {".mp4", ".webm", ".mov", ".avi", ".mkv"}


def _media_type_from_ext(suffix: str) -> str:
    s = suffix.lower()
    if s in _IMAGE_EXTS:
        return "image"
    if s in _AUDIO_EXTS:
        return "audio"
    if s in _VIDEO_EXTS:
        return "video"
    return ""


_IMAGE_MIMETYPES = {
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


def _get_server_media_dir() -> Path:
    """Return the per-user server media directory.

    Thin delegate to :func:`~vtscore.security.path_validation.example_media_dir`,
    which is the single definition of where example media lives so that the
    routes here (all writers) and the library-tier readers - media seeding,
    label building, the ``example_media`` sentinel resolver - cannot disagree
    about it in multi-user mode.
    """
    from vtscore.security.path_validation import example_media_dir

    return example_media_dir()


def save_example_media_bytes(data: bytes, original_name: str) -> str:
    """Write *data* into the per-user ``example_media/`` directory.

    Returns the generated storage filename (a random hex name keeping
    *original_name*'s suffix, since the suffix drives media-type inference
    and decoding downstream).  The caller-supplied name is never used as a
    path component, so a hostile filename from a plugin or a remote source
    cannot escape the directory.

    Shared by every route that materialises fetched bytes as an example:
    the datasource-importer single fetch and the seed-importer batch, which
    must agree on the naming and the destination or the resulting
    ``{type: "media", value: <filename>}`` examples would not resolve.
    """
    import uuid

    suffix = Path(original_name).suffix or ".bin"
    safe_name = f"{uuid.uuid4().hex}{suffix}"
    media_dir = _get_server_media_dir()
    media_dir.mkdir(parents=True, exist_ok=True)
    (media_dir / safe_name).write_bytes(data)
    return safe_name


@media_server_bp.route("/api/server-media-files/upload", methods=["POST"])
@media_server_bp.response(201, ServerMediaUploadResponseSchema)
@media_server_bp.alt_response(
    400,
    description=(
        "Missing or malformed multipart body (no file / no filename / invalid crop_params for the given media type)."
    ),
)
def upload_server_media_file():
    """Upload a media file to the user's example_media/ dir and return its filename.

    Optional form fields:

    * ``media_type``: required when ``crop_params`` is present (``"audio"``
      or ``"image"``); identifies which bounded clipper to apply.
    * ``crop_params``: JSON object with the user-cropped bounds.  When set,
      the file is cropped server-side before being saved, so the persisted
      example is the cropped sub-region (and downstream code that reads
      the saved file by name does not need any changes).

    A ``media_type`` of ``"face"`` also reads the picture's Face Quality for
    the ``face_hard_view`` verdict (#5372).
    """
    import json
    import uuid

    if "file" not in request.files:
        abort(400, message="No file provided")

    file = request.files["file"]
    if not file.filename:
        abort(400, message="No file selected")

    suffix = Path(file.filename).suffix or ".bin"
    safe_name = f"{uuid.uuid4().hex}{suffix}"
    media_dir = _get_server_media_dir()
    media_dir.mkdir(parents=True, exist_ok=True)
    dest = media_dir / safe_name
    file.save(dest)

    crop_raw = request.form.get("crop_params")
    if crop_raw:
        try:
            crop_params = json.loads(crop_raw)
        except (TypeError, ValueError):
            crop_params = None
        if isinstance(crop_params, dict):
            media_type = request.form.get("media_type", "").strip()
            try:
                from vtscore.media.cropping import crop_file_bytes

                cropped = crop_file_bytes(dest, media_type, crop_params)
                dest.write_bytes(cropped)
            except (ValueError, FileNotFoundError):
                dest.unlink(missing_ok=True)
                abort(400, message="Invalid crop_params for this media type")

    response: dict[str, object] = {"filename": safe_name, "original_name": file.filename}
    if request.form.get("media_type", "").strip() == "face":
        from vtscore.media.face import imagekit_bridge

        response["face_hard_view"] = imagekit_bridge.hard_view_of_file(dest)
    return response


@media_server_bp.route("/api/server-media-files/<path:filename>/thumbnail", methods=["GET"])
@media_server_bp.alt_response(400, description="Filename escapes the example_media directory.")
@media_server_bp.alt_response(404, description="File not found, or media type has no thumbnail.")
@media_server_bp.alt_response(500, description="Thumbnail could not be generated.")
def server_media_file_thumbnail(filename: str):
    """Return a small image preview of an example media file.

    Used by the new-model dialog to show the user which example was selected.
    For images this serves the file bytes; for audio it returns a waveform PNG;
    for video it returns the middle-frame PNG.  Other media types return 404.
    """
    media_dir = _get_server_media_dir()
    file_path = media_dir / filename

    try:
        file_path.resolve().relative_to(media_dir.resolve())
    except ValueError:
        abort(400, message="Invalid filename")

    if not file_path.is_file():
        abort(404, message=f"File not found: {filename}")

    suffix = file_path.suffix.lower()
    media_type = _media_type_from_ext(suffix)

    if media_type == "image":
        mimetype = _IMAGE_MIMETYPES.get(suffix, "image/jpeg")
        return image_thumbnail_response(file_path.read_bytes(), mimetype, file_path.name)

    if media_type == "audio":
        from vtscore.media.audio.media_type import generate_waveform_thumbnail_from_file

        thumb = generate_waveform_thumbnail_from_file(file_path)
        if thumb is None:
            abort(500, message="Could not generate audio thumbnail")
        return send_file(
            io.BytesIO(thumb),
            mimetype="image/png",
            download_name=f"{file_path.stem}_waveform.png",
        )

    if media_type == "video":
        from vtscore.media.video.media_type import generate_video_thumbnail_from_file

        thumb = generate_video_thumbnail_from_file(file_path)
        if thumb is None:
            abort(500, message="Could not generate video thumbnail")
        return send_file(
            io.BytesIO(thumb),
            mimetype="image/png",
            download_name=f"{file_path.stem}_frame.png",
        )

    abort(404, message=f"No thumbnail available for {suffix}")


@media_server_bp.route("/api/server-media-files/<path:filename>/image", methods=["GET"])
@media_server_bp.alt_response(400, description="Filename escapes the example_media directory.")
@media_server_bp.alt_response(404, description="File not found, or not an image.")
def server_media_file_image(filename: str):
    """Return the full-size bytes of an image example.

    The thumbnail above is bounded for a row of tiles.  The Face compare layout
    (#5642) puts an example beside the face being voted on, to be compared part
    by part, which needs every pixel the user uploaded.  A format no browser
    draws (a TIFF) is served as a lossless PNG of the same pixels, as
    ``/api/medias/<id>/image`` does (#5771).
    """
    from vtscore.media.image.display import browser_display_bytes  # noqa: PLC0415

    media_dir = _get_server_media_dir()
    file_path = media_dir / filename

    try:
        file_path.resolve().relative_to(media_dir.resolve())
    except ValueError:
        abort(400, message="Invalid filename")

    if not file_path.is_file():
        abort(404, message=f"File not found: {filename}")

    suffix = file_path.suffix.lower()
    if _media_type_from_ext(suffix) != "image":
        abort(404, message=f"Not an image: {suffix}")

    data = file_path.read_bytes()
    mimetype = _IMAGE_MIMETYPES.get(suffix, "image/jpeg")
    download_name = file_path.name
    stand_in = browser_display_bytes(data)
    if stand_in is not None:
        data, mimetype = stand_in
        download_name = f"{file_path.stem}.png"
    return send_file(
        io.BytesIO(data),
        mimetype=mimetype,
        download_name=download_name,
    )


@media_server_bp.route("/api/server-media-files/<path:filename>/face-hard-view", methods=["GET"])
@media_server_bp.response(200, ServerMediaFaceHardViewResponseSchema)
@media_server_bp.alt_response(400, description="Filename escapes the example_media directory.")
@media_server_bp.alt_response(404, description="File not found, or not an image.")
def server_media_file_face_hard_view(filename: str):
    """Say whether the face in an image example is a hard view (#5372).

    The Face compare layout's checklist (#5643) tells the user when either face
    is a hard view, so they expect a weaker comparison.  A face of the dataset
    carries its verdict on its batch metadata; a detector's example picture is
    a file of the user's with no stamped quality, so the server's face provider
    reads it here.  The verdict is advice: ``null`` when Face is off, no face is
    found, or the provider fails.
    """
    from vtscore.media.face import imagekit_bridge

    media_dir = _get_server_media_dir()
    file_path = media_dir / filename

    try:
        file_path.resolve().relative_to(media_dir.resolve())
    except ValueError:
        abort(400, message="Invalid filename")

    if not file_path.is_file():
        abort(404, message=f"File not found: {filename}")

    if _media_type_from_ext(file_path.suffix) != "image":
        abort(404, message=f"Not an image: {file_path.suffix.lower()}")

    return {"face_hard_view": imagekit_bridge.hard_view_of_file(file_path)}


@media_server_bp.route("/api/server-media-files", methods=["GET"])
@media_server_bp.response(200, ServerMediaListResponseSchema)
def list_server_media_files():
    """List media files saved on the server in the user's example_media/ dir."""
    media_dir = _get_server_media_dir()
    if not media_dir.is_dir():
        return {"files": []}

    files = []
    for p in sorted(media_dir.iterdir()):
        if p.is_file() and not p.name.startswith("."):
            files.append(
                {
                    "name": p.stem,
                    "filename": p.name,
                    "size_bytes": p.stat().st_size,
                }
            )
    return {"files": files}


@media_server_bp.route("/api/example-sort-server", methods=["POST"])
@media_server_bp.arguments(ExampleSortServerRequestSchema)
@media_server_bp.response(200, ExampleSortResponseSchema)
@media_server_bp.alt_response(
    400,
    description=("Empty/escaping filename, or crop_params combined with more than one filename."),
)
@media_server_bp.alt_response(404, description="File not found.")
@media_server_bp.alt_response(500, description="Example sort failed.")
def example_sort_server(body: dict):
    """Sort medias by similarity to one or more server-side media files.

    A single filename sorts by cosine similarity to that example; several
    filenames sort against the centroid of their (L2-normalised)
    embeddings, so the ranking reflects what the examples have in common.

    Optional ``crop_params`` body field carries a JSON-compatible dict with
    bounds for a user-cropped sub-region (audio: ``{"start", "end"}``;
    image: ``{"box": [...]}``).  Crop bounds describe a single example, so
    the field is rejected when more than one filename is given.  When set,
    the file is cropped server-side before embedding.
    """
    filenames = [f.strip() for f in body["filenames"]]
    if any(not f for f in filenames):
        abort(400, message="filenames must be non-empty")

    media_dir = _get_server_media_dir()
    file_paths = []
    for filename in filenames:
        file_path = media_dir / filename

        # Ensure path doesn't escape the server media directory
        try:
            file_path.resolve().relative_to(media_dir.resolve())
        except ValueError:
            abort(400, message=f"Invalid filename: {filename}")

        if not file_path.is_file():
            abort(404, message=f"File not found: {filename}")
        file_paths.append(file_path)

    crop_params = body.get("crop_params") if isinstance(body.get("crop_params"), dict) else None
    if crop_params and len(file_paths) > 1:
        abort(400, message="crop_params applies to a single example; omit it when passing multiple filenames")

    try:
        from vtscore.training.query_sort import apply_crop_or_keep, example_sort_cuts_from_paths

        if crop_params:
            # Crop into a temp file so the saved server-side example is unchanged.
            import uuid

            from vtscore.config import DATA_DIR

            file_path = file_paths[0]
            DATA_DIR.mkdir(exist_ok=True)
            tmp = DATA_DIR / f"temp_example_{uuid.uuid4().hex}{file_path.suffix or '.bin'}"
            tmp.write_bytes(file_path.read_bytes())
            try:
                apply_crop_or_keep(tmp, crop_params)
                results, cuts = example_sort_cuts_from_paths([tmp])
            finally:
                tmp.unlink(missing_ok=True)
        else:
            results, cuts = example_sort_cuts_from_paths(file_paths)
        return windowed_sort_response(results, cuts.threshold, cuts.acq_threshold, line=cuts.line, window=False)
    except HTTPException:
        raise
    except Exception as exc:
        import logging

        logging.getLogger(__name__).exception("example-sort-server failed")
        abort(500, message=f"Example sort failed: {format_exception_detail(exc)}")


def _confine_origin_params(origin: dict) -> dict:
    """Return *origin* with approved paths, or abort 400 if one escapes.

    The origin dict comes verbatim from the request body, so any path-like
    params must pass the same confinement check ``_load_from_origin``
    applies before they can point a filesystem-backed source (server_folder,
    server_files) outside the user's allowed directory.  The returned copy
    carries the paths the check approved, so a relative param cannot be
    validated against the user's data dir and then read relative to the
    process CWD.  A no-op in single-user mode, where the base dir is
    unrestricted.  URL params are exempt from the path check: the URL-backed
    sources re-run ``validate_url`` at fetch time (see
    :mod:`vtscore.security.origin_validation`).
    """
    from vtscore.security.origin_validation import confine_origin_params

    try:
        return confine_origin_params(origin)
    except ValueError as exc:
        abort(400, message=str(exc))


@media_server_bp.route("/api/example-sort-origin", methods=["POST"])
@media_server_bp.arguments(ExampleSortOriginRequestSchema)
@media_server_bp.response(200, ExampleSortResponseSchema)
@media_server_bp.alt_response(
    400,
    description="No media source for the given origin, or no medias loaded.",
)
@media_server_bp.alt_response(404, description="File not found at the given key.")
@media_server_bp.alt_response(500, description="Example sort failed.")
def example_sort_origin(body: dict):
    """Sort medias by similarity to a media file resolved from an origin.

    Accepts a JSON body with ``origin`` (an origin dict as stored on medias)
    and ``key`` (the item key / relative path within the source).  The file
    is fetched via the :class:`~vtscore.datasets.sources.base.MediaSource`
    abstraction, embedded, and used for cosine-similarity sorting.

    Example request::

        {
            "origin": {"importer": "server_folder", "params": {"path": "/data/sounds"}},
            "key": "subdir/audio123.wav"
        }
    """
    origin = body["origin"]
    key = body["key"].strip()
    if not key:
        abort(400, message="key is required")

    if not snapshot_medias():
        abort(400, message="No medias loaded")

    origin = _confine_origin_params(origin)

    from vtscore.datasets.sources import get_source_for_origin

    source = get_source_for_origin(origin)
    if source is None:
        abort(400, message=f"No media source available for origin type: {origin.get('importer', '')}")

    crop_params = body.get("crop_params") if isinstance(body.get("crop_params"), dict) else None

    try:
        fetched = source.fetch_item(key)

        # Pathless sources (archive members) re-supply the item's precomputed
        # vector instead of bytes; sort directly on it, exactly as
        # ``example_sort_by_id`` reuses an in-memory embedding. Cropping needs
        # the actual bytes, which this path deliberately never materialises.
        if fetched.path is None and fetched.embedding is not None:
            if crop_params:
                abort(400, message="Cannot crop an archive-member example (no extracted bytes)")
            from vtscore.training.query_sort import cosine_sort_cuts

            results, cuts = cosine_sort_cuts(fetched.embedding)
            return windowed_sort_response(results, cuts.threshold, cuts.acq_threshold, line=cuts.line, window=False)

        file_path = fetched.path
        if file_path is None:
            abort(404, message=f"File not found: {key}")

        from vtscore.training.query_sort import apply_crop_or_keep, example_sort_cuts_from_paths

        if crop_params:
            import uuid

            from vtscore.config import DATA_DIR

            DATA_DIR.mkdir(exist_ok=True)
            tmp = DATA_DIR / f"temp_example_{uuid.uuid4().hex}{file_path.suffix or '.bin'}"
            tmp.write_bytes(file_path.read_bytes())
            try:
                apply_crop_or_keep(tmp, crop_params)
                results, cuts = example_sort_cuts_from_paths([tmp])
            finally:
                tmp.unlink(missing_ok=True)
        else:
            results, cuts = example_sort_cuts_from_paths([file_path])
        return windowed_sort_response(results, cuts.threshold, cuts.acq_threshold, line=cuts.line, window=False)
    except HTTPException:
        raise
    except Exception as exc:
        import logging

        logging.getLogger(__name__).exception("example-sort-origin failed")
        abort(500, message=f"Example sort failed: {format_exception_detail(exc)}")
    finally:
        source.cleanup()


def _media_extension(media: dict) -> str:
    """Return the file extension (with leading dot) for a loaded media.

    Falls back to ``.wav`` for audio (the on-the-fly serving format),
    ``.bin`` for unknown types.
    """
    filename = media.get("filename", "")
    suffix = Path(filename).suffix
    if suffix:
        return suffix
    media_type = media.get("media_type", "")
    if media_type == "audio":
        return ".wav"
    if media_type == "image":
        return ".jpg"
    if media_type == "video":
        return ".mp4"
    if media_type == "text":
        return ".txt"
    return ".bin"


def _resolve_media_bytes(media: dict) -> bytes | None:
    """Return the raw bytes for a loaded media item.

    Delegates to the media type's resolver (inline bytes -> lazy clip ->
    archive member -> local path -> remote URL) so it handles every backing
    the byte routes do, then adds a text fallback (text media stores its
    content as ``media_string``, which the byte resolver doesn't produce).
    """
    from vtscore.media import get as get_media_type  # noqa: PLC0415

    try:
        mt = get_media_type(media.get("media_type", ""))
    except KeyError:
        mt = None
    if mt is not None:
        data = mt._resolve_media_bytes(media)
        if data is not None:
            return data

    media_string = media.get("media_string")
    if media_string is not None:
        return media_string.encode("utf-8")

    media_bytes = media.get("media_bytes")
    if media_bytes is not None:
        return media_bytes
    from vtscore.media.clipping.lazy_clip import recipe_is_exclusive  # noqa: PLC0415

    media_path = media.get("media_path")
    # A unit whose recipe no longer replays (a cleaned item, a converter
    # output) names its *source* here; the resolver above already refused it.
    if media_path and not recipe_is_exclusive(media):
        from vtscore.security.path_validation import resolve_media_file_path  # noqa: PLC0415

        p = resolve_media_file_path(media_path)
        if p is not None and p.exists():
            return p.read_bytes()
    return None


@media_server_bp.route("/api/example-sort-by-id", methods=["POST"])
@media_server_bp.arguments(ExampleSortByIdRequestSchema)
@media_server_bp.response(200, ExampleSortResponseSchema)
@media_server_bp.alt_response(400, description="No medias loaded, or media_id not in the loaded snapshot.")
@media_server_bp.alt_response(
    404, description="Media not found, or its bytes are unavailable when cropping is requested."
)
@media_server_bp.alt_response(500, description="Example sort failed.")
def example_sort_by_id(body: dict):
    """Sort medias by similarity to an already-loaded media item.

    When ``crop_params`` is absent the existing ``media["embeddings"]``
    vector is reused (no fetch, no re-embed).  When set, the media's bytes are
    materialised, cropped, and re-embedded before sorting.
    """
    media_id = body["media_id"]

    if not snapshot_medias():
        abort(400, message="No medias loaded")

    media = get_media(media_id)
    if media is None:
        abort(400, message=f"Media id {media_id} is not loaded")

    crop_params = body.get("crop_params") if isinstance(body.get("crop_params"), dict) else None

    try:
        from vtscore.training.query_sort import (
            apply_crop_or_keep,
            cosine_sort_cuts,
            example_sort_cuts_from_paths,
        )

        if crop_params:
            media_bytes = _resolve_media_bytes(media)
            if media_bytes is None:
                abort(404, message="Media bytes unavailable for cropping")

            import uuid

            DATA_DIR.mkdir(exist_ok=True)
            tmp = DATA_DIR / f"temp_example_{uuid.uuid4().hex}{_media_extension(media)}"
            tmp.write_bytes(media_bytes)
            try:
                apply_crop_or_keep(tmp, crop_params)
                results, cuts = example_sort_cuts_from_paths([tmp])
            finally:
                tmp.unlink(missing_ok=True)
        else:
            # Sort by this media's own vector in the score embedder's space
            # (patch-else-text; the v3 routing table), so the query matches the
            # haystack cosine_sort_active scores against.
            from vtscore.embedding.media_vectors import media_embedding
            from vtscore.state.core import get_active_context

            score_name = get_active_context().routed_embedder("score")
            embedding = media_embedding(media, score_name)
            if embedding is None:
                abort(400, message="Media has no embedding (cannot sort)")
            from vtscore.training.query_sort import _voted_media_ids

            # The line leaves the example out of its count, with the voted media (#4779).
            results, cuts = cosine_sort_cuts(embedding, exclude_ids=_voted_media_ids() | {media_id})
        return windowed_sort_response(results, cuts.threshold, cuts.acq_threshold, line=cuts.line, window=False)
    except HTTPException:
        raise
    except Exception as exc:
        import logging

        logging.getLogger(__name__).exception("example-sort-by-id failed")
        abort(500, message=f"Example sort failed: {format_exception_detail(exc)}")


@media_server_bp.route("/api/server-media-files/from-media-id", methods=["POST"])
@media_server_bp.arguments(ServerMediaFromMediaIdRequestSchema)
@media_server_bp.response(201, ServerMediaUploadResponseSchema)
@media_server_bp.alt_response(400, description="media_id not loaded, or invalid crop_params.")
@media_server_bp.alt_response(404, description="Media bytes unavailable.")
def server_media_file_from_media_id(body: dict):
    """Save a loaded media's bytes to the example_media/ directory.

    Used by the right-click ``Use as detector seed`` flow: the loaded
    media is materialised to disk so the new-detector form can reference
    it as ``media_example`` (the same field the upload path returns).
    """
    import uuid

    media_id = body["media_id"]
    media = get_media(media_id)
    if media is None:
        abort(400, message=f"Media id {media_id} is not loaded")

    media_bytes = _resolve_media_bytes(media)
    if media_bytes is None:
        abort(404, message="Media bytes unavailable")

    crop_params = body.get("crop_params") if isinstance(body.get("crop_params"), dict) else None
    if crop_params:
        media_type = media.get("media_type", "")
        try:
            from vtscore.media.cropping import crop_file_bytes

            DATA_DIR.mkdir(exist_ok=True)
            tmp = DATA_DIR / f"temp_seed_{uuid.uuid4().hex}{_media_extension(media)}"
            tmp.write_bytes(media_bytes)
            try:
                media_bytes = crop_file_bytes(tmp, media_type, crop_params)
            finally:
                tmp.unlink(missing_ok=True)
        except (ValueError, FileNotFoundError):
            abort(400, message="Invalid crop_params for this media type")

    suffix = _media_extension(media)
    safe_name = f"{uuid.uuid4().hex}{suffix}"
    media_dir = _get_server_media_dir()
    media_dir.mkdir(parents=True, exist_ok=True)
    dest = media_dir / safe_name
    dest.write_bytes(media_bytes)

    original = media.get("filename") or media.get("origin_name") or f"media_{media_id}{suffix}"
    response: dict[str, object] = {"filename": safe_name, "original_name": original}
    if media.get("media_type") == "face":
        from vtscore.media.face import imagekit_bridge

        # The stamped quality is the face as its photo showed it; a crop is a new picture, so read that.
        hard_view = None if crop_params else imagekit_bridge.media_hard_view(media)
        response["face_hard_view"] = hard_view if hard_view is not None else imagekit_bridge.hard_view_of_file(dest)
    return response
