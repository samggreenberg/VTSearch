"""Dataset load endpoints: demo, file, browser-folder upload, source
reload, plus export and clear.

Built on ``flask_smorest`` so these routes appear in
``/api/openapi.json``.

Routes with a single marshmallow-able body (``load-demo``, ``load-source``,
``clear``) use the standard ``@arguments`` + ``@response``
decorators. Schema-level validation failures (missing required ``path`` /
``name`` / ``source``) surface as 422 with the standard ``errors``
envelope; handler-level rejects (unknown demo, invalid path, importer
not available) keep their HTTP codes (400 / 500) with the standard
``message`` envelope (except 404s, which the app-level ``NotFound``
handler intercepts (see plan doc).

Routes whose request body is multipart (``import-local-folder``,
``import-local-files``, ``load-file``) or whose success body is a binary stream (``export``)
omit ``@arguments`` and declare error responses via ``alt_response``;
same pattern as ``add-to-pile`` / ``server-media-files/upload`` /
``server-media-files/<f>/thumbnail`` in ``media/list.py`` and
``media/server.py``.
"""

import io
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from flask import request, send_file
from flask_smorest import Blueprint, abort

import vtscore.security.path_validation as _paths
from vtscore.config import DATA_DIR
from vtscore.datasets import DEMO_DATASETS, export_dataset_to_file, get_importer
from vtscore.datasets.blur_state import blur_overrides
from vtscore.datasets.importers.base import OutputSpec, parse_output_specs
from vtscore.datasets.load_multi import _run_multi_output_load_in_background
from vtscore.datasets.load_origin import _run_origin_load_in_background
from vtscore.datasets.load_pipeline import _run_importer_in_background
from vtscore.datasets.load_workers import _parse_embedder_list
from vtscore.datasets.registry import remove_loaded_id as _reg_remove_loaded
from vtsearch.runtime.autofind import import_post_load
from vtsearch.runtime.import_hooks import fire_dataset_imported
from vtsearch.routes._context import require_dataset_header
from vtsearch.routes._http import format_exception_detail
from vtsearch.routes._policy import abort_if_semantic_only_embedders
from vtsearch.routes.datasets._helpers import _safe_relative_upload_path
from vtsearch.schemas.datasets.load import (
    DatasetClearResponseSchema,
    DatasetLoadDemoRequestSchema,
    DatasetLoadSourceRequestSchema,
    DatasetLoadStartedResponseSchema,
)
from vtsearch.state import get_active_context, snapshot_medias, unregister_context

datasets_load_bp = Blueprint(
    "datasets_load",
    __name__,
    description="Load datasets from demos, files, folders, origins; export and clear.",
)

LOCAL_UPLOADS_DIR = DATA_DIR / "local_uploads"


def _form_flag(raw: str | None) -> bool:
    """Parse a multipart checkbox value (``"true"``/``"false"``) to ``bool``."""
    return (raw or "").strip().lower() == "true"


def _parse_form_embedders(form, primary: str) -> list[str] | None:
    """Parse the multipart ``embedders`` field (v3 trio) into an ordered list.

    The local-folder / local-files upload flows POST the bound trio as a JSON
    array string under ``embedders``.  Returns ``None`` when absent (the caller
    falls back to the single ``embedder`` field).  The *primary* embedder leads
    the list even if the client omitted it from the array.

    Doubles as the Semantic-lock gate for the two local-upload routes: a
    ``semantic_only`` instance rejects (400) a request naming a patch or
    structural embedder, which its own pickers never offer.
    """
    embedders = _parse_embedder_list(form.get("embedders"))
    if embedders and primary and primary not in embedders:
        embedders = [primary, *embedders]
    abort_if_semantic_only_embedders(embedders or [primary])
    return embedders


def _parse_clipper_params(raw: str) -> dict | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("clipper_params must be a JSON object")
        return parsed
    except (ValueError, TypeError) as exc:
        abort(400, message=f"Invalid clipper_params: {exc}")


def _save_uploaded_files_to_temp(files, upload_dir: Path) -> int:
    """Stream each uploaded file into *upload_dir*; return saved count."""
    saved = 0
    for f in files:
        rel = _safe_relative_upload_path(f.filename or "")
        if rel is None:
            continue
        dest = upload_dir / Path(*rel.parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        f.save(dest)
        saved += 1
    return saved


def _build_local_folder_field_values(form, upload_dir: Path, clipper_params: dict | None) -> dict:
    """Translate the multipart form into the importer's field_values dict."""
    field_values: dict = {
        "path": str(upload_dir),
        "media_type": (form.get("media_type") or "").strip(),
        "recursive": (form.get("recursive") or "true").strip().lower() not in ("false", "0", "no", "off"),
    }
    for key in ("embedder", "source_specs", "cleaners"):
        val = (form.get(key) or "").strip()
        if val:
            field_values[key] = val
    clipper = (form.get("clipper") or "").strip()
    if clipper:
        field_values["clipper"] = clipper
        if clipper_params is not None:
            field_values["clipper_params"] = clipper_params
    return field_values


def _extract_clipper_config(field_values: dict) -> tuple[str, dict | None, list[dict] | None]:
    """Pop clipper-related keys; mutate *field_values* in place.

    Returns ``(clipper_name, clipper_params, chain_steps)``, where the chain
    already carries the import's enabled cleanup gates as trailing ``cleaner``
    steps (they always run last, on the finished units).
    """
    from vtscore.datasets.clipper_chain import append_cleaner_steps
    from vtscore.datasets.load_workers import _parse_chain_field

    clipper_name = field_values.pop("clipper", "") or ""
    clipper_params = field_values.pop("clipper_params", None)
    chain_steps = _parse_chain_field(field_values.pop("clipper_chain", None))
    chain_steps = append_cleaner_steps(chain_steps, field_values.pop("cleaners", None))
    field_values["clipper"] = clipper_name
    return clipper_name, clipper_params, chain_steps


def _parse_form_outputs(form) -> list[OutputSpec]:
    """Parse the multipart ``outputs`` field (a JSON array string) of a multi-dataset upload.

    Absent or empty means a single-dataset upload.  A malformed list aborts
    400 with the validator's message.
    """
    try:
        return parse_output_specs(form.get("outputs"))
    except ValueError as exc:
        abort(400, message=f"Invalid outputs: {exc}")


def _start_local_multi_import(
    importer,
    field_values: dict,
    outputs: list[OutputSpec],
    *,
    upload_dir: Path,
    form,
    origin_importer: str,
    origin_key: str,
    default_name: str,
) -> list[str]:
    """Run a browser upload as a multi-dataset import; return its task ids.

    The upload has already been staged into *upload_dir*; the shared importer
    walks it once and every output becomes its own dataset.  The origins are
    the same synthetic ``<browser_upload>`` the single-dataset path records
    (the staged files are deleted as soon as the importer is done, so a real
    path would be misleading), one per output with that output's media type.
    """
    for output in outputs:
        abort_if_semantic_only_embedders([output.embedder, *(output.embedders or [])])
    field_values["dataset_name"] = (form.get("dataset_name") or "").strip() or default_name
    field_values["build_projection"] = form.get("build_projection") or ""
    field_values["merge_near_duplicates"] = form.get("merge_near_duplicates") or ""

    def _origin(_output: OutputSpec, narrowed: dict) -> dict:
        return {
            "importer": origin_importer,
            "params": {origin_key: "<browser_upload>", "media_type": narrowed.get("media_type", "")},
        }

    return _run_multi_output_load_in_background(
        importer,
        field_values,
        outputs,
        post_load=import_post_load(form.get("autofind")),
        on_finished=fire_dataset_imported,
        origin_for=_origin,
        cleanup=lambda: shutil.rmtree(upload_dir, ignore_errors=True),
    )


def _started(task_ids: list[str]) -> dict:
    """The ``DatasetLoadStartedResponseSchema`` body for *task_ids* (first one as ``task_id``)."""
    return {"ok": True, "message": "Loading started", "task_id": task_ids[0] if task_ids else "", "task_ids": task_ids}


def _make_local_folder_loader(importer, field_values: dict, upload_dir: Path, media_type: str):
    """Build the ``target_medias -> None`` task that the importer will run."""
    from vtscore.datasets.load_pipeline import auto_chunk_size, consume_chunks_into

    use_chunked = getattr(importer, "supports_chunked", False)
    chunk_size = auto_chunk_size(media_type) if use_chunked else 0

    def _load(target_medias):
        try:
            if use_chunked:
                consume_chunks_into(target_medias, importer.run_chunked(field_values, chunk_size))
            else:
                importer.run(field_values, target_medias)
        finally:
            shutil.rmtree(upload_dir, ignore_errors=True)

    return _load


@datasets_load_bp.route("/api/dataset/import-local-folder", methods=["POST"])
@datasets_load_bp.response(200, DatasetLoadStartedResponseSchema)
@datasets_load_bp.alt_response(
    400,
    description=(
        "Multipart body is missing the ``files`` field, has no valid files, is "
        "missing ``media_type``, or carries malformed ``clipper_params``."
    ),
)
@datasets_load_bp.alt_response(500, description="The server_folder importer is unavailable.")
def import_local_folder():
    """Import a folder uploaded from the user's *browser* machine.

    The browser uses ``<input type="file" webkitdirectory>`` to let the
    user pick a directory; each selected ``File`` is appended to the
    multipart body under the key ``"files"`` with its ``webkitRelativePath``
    as the multipart filename.  We stream each file to a temporary
    directory on the server (preserving sub-directory structure) and then
    delegate to the regular folder importer to do the actual scanning,
    embedding, and dataset registration.  The temp directory is removed
    once the importer finishes (success or failure).

    An ``outputs`` form field (a JSON array, one object per dataset) makes
    this a multi-dataset import (#4703): the upload is walked once and every
    output lands as its own dataset; ``task_ids`` then lists one task per
    dataset and ``media_type`` is optional.
    """
    files = request.files.getlist("files")
    if not files:
        abort(400, message="No files uploaded")

    importer = get_importer("server_folder")
    if importer is None:
        abort(500, message="server_folder importer not available")

    outputs = _parse_form_outputs(request.form)
    media_type = (request.form.get("media_type") or "").strip()
    if not media_type and not outputs:
        abort(400, message="Missing required field: 'media_type'")

    clipper_params = _parse_clipper_params(request.form.get("clipper_params") or "")

    LOCAL_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    upload_dir = Path(tempfile.mkdtemp(prefix="local_folder_", dir=LOCAL_UPLOADS_DIR))

    try:
        saved = _save_uploaded_files_to_temp(files, upload_dir)
    except Exception:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise
    if saved == 0:
        shutil.rmtree(upload_dir, ignore_errors=True)
        abort(400, message="No valid files in upload")

    field_values = _build_local_folder_field_values(request.form, upload_dir, clipper_params)

    if outputs:
        task_ids = _start_local_multi_import(
            importer,
            field_values,
            outputs,
            upload_dir=upload_dir,
            form=request.form,
            origin_importer="server_folder",
            origin_key="path",
            default_name="Local folder upload",
        )
        return _started(task_ids)

    # Origin is intentionally synthetic; the on-disk path is a temp dir we
    # are about to delete, so storing it on each media would be misleading
    # and ``can_reload_from_origin`` would (correctly) refuse to reload.
    origin = {
        "importer": "server_folder",
        "params": {"path": "<browser_upload>", "media_type": media_type},
    }

    clipper_name, clipper_params_out, chain_steps = _extract_clipper_config(field_values)
    loader = _make_local_folder_loader(importer, field_values, upload_dir, media_type)

    from vtsearch.auth import get_current_user
    from vtscore.datasets.load_workers import _normalize_media_type

    dataset_name = (request.form.get("dataset_name") or "").strip() or "Local folder upload"
    task_id = _run_origin_load_in_background(
        loader,
        origin,
        name=dataset_name,
        clipper=clipper_name,
        clipper_params=clipper_params_out,
        chain_steps=chain_steps,
        embedder=field_values.get("embedder", ""),
        embedders=_parse_form_embedders(request.form, field_values.get("embedder", "")),
        created_by=get_current_user(),
        media_type=_normalize_media_type(media_type),
        build_projection=_form_flag(request.form.get("build_projection")),
        merge_near_duplicates=_form_flag(request.form.get("merge_near_duplicates")),
        post_load=import_post_load(request.form.get("autofind")),
        on_finished=fire_dataset_imported,
    )
    return _started([str(task_id)] if task_id else [])


@datasets_load_bp.route("/api/dataset/import-local-files", methods=["POST"])
@datasets_load_bp.response(200, DatasetLoadStartedResponseSchema)
@datasets_load_bp.alt_response(
    400,
    description=(
        "Multipart body is missing the ``paths_file`` field, is missing "
        "``media_type``, or carries malformed ``clipper_params``."
    ),
)
@datasets_load_bp.alt_response(500, description="The server_files importer is unavailable.")
def import_local_files():
    """Import a paths file uploaded from the user's *browser* machine.

    The browser picks a single file (a ``.txt`` / ``.list`` with one
    server-side media path per line, or a ``.npz`` archive that also
    supplies pre-computed embedding vectors) and POSTs it as the
    multipart field ``paths_file``.  We stream it to a server-side
    temporary directory and then delegate to the regular
    :mod:`server_files` importer for resolution and embedding.  The
    temp directory is removed once the importer finishes (success or
    failure).

    Accepts the same ``outputs`` form field as ``import-local-folder`` for a
    multi-dataset import (#4703).
    """
    storage = request.files.get("paths_file")
    if not storage or not storage.filename:
        abort(400, message="No paths file uploaded")

    importer = get_importer("server_files")
    if importer is None:
        abort(500, message="server_files importer not available")

    outputs = _parse_form_outputs(request.form)
    media_type = (request.form.get("media_type") or "").strip()
    if not media_type and not outputs:
        abort(400, message="Missing required field: 'media_type'")

    clipper_params = _parse_clipper_params(request.form.get("clipper_params") or "")

    LOCAL_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    upload_dir = Path(tempfile.mkdtemp(prefix="local_files_", dir=LOCAL_UPLOADS_DIR))
    # Preserve the suffix so the importer picks the right reader (.txt vs .npz).
    suffix = Path(storage.filename).suffix
    paths_file = upload_dir / f"paths_file{suffix}"
    try:
        storage.save(paths_file)
    except Exception:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise

    field_values: dict = {
        "media_type": media_type,
        "paths_file": str(paths_file),
    }
    for key in ("embedder", "source_specs", "cleaners"):
        val = (request.form.get(key) or "").strip()
        if val:
            field_values[key] = val
    clipper = (request.form.get("clipper") or "").strip()
    if clipper:
        field_values["clipper"] = clipper
        if clipper_params is not None:
            field_values["clipper_params"] = clipper_params

    if outputs:
        task_ids = _start_local_multi_import(
            importer,
            field_values,
            outputs,
            upload_dir=upload_dir,
            form=request.form,
            origin_importer="server_files",
            origin_key="paths_file",
            default_name="Local files upload",
        )
        return _started(task_ids)

    # Origin is intentionally synthetic; the on-disk paths file is in a temp
    # dir we are about to delete, so storing it on each media would be
    # misleading and ``can_reload_from_origin`` would (correctly) refuse to
    # reload.
    origin = {
        "importer": "server_files",
        "params": {"paths_file": "<browser_upload>", "media_type": media_type},
    }

    clipper_name, clipper_params_out, chain_steps = _extract_clipper_config(field_values)
    loader = _make_local_folder_loader(importer, field_values, upload_dir, media_type)

    from vtsearch.auth import get_current_user
    from vtscore.datasets.load_workers import _normalize_media_type

    dataset_name = (request.form.get("dataset_name") or "").strip() or "Local files upload"
    task_id = _run_origin_load_in_background(
        loader,
        origin,
        name=dataset_name,
        clipper=clipper_name,
        clipper_params=clipper_params_out,
        chain_steps=chain_steps,
        embedder=field_values.get("embedder", ""),
        embedders=_parse_form_embedders(request.form, field_values.get("embedder", "")),
        created_by=get_current_user(),
        media_type=_normalize_media_type(media_type),
        build_projection=_form_flag(request.form.get("build_projection")),
        merge_near_duplicates=_form_flag(request.form.get("merge_near_duplicates")),
        post_load=import_post_load(request.form.get("autofind")),
        on_finished=fire_dataset_imported,
    )
    return _started([str(task_id)] if task_id else [])


def _apply_demo_clip_fields(
    field_values: dict,
    clipper_name: str,
    clipper_params: dict | None,
    cleaners: Any,
) -> None:
    """Copy the demo body's clipper / cleanup selection onto *field_values*.

    ``clipper_params`` only rides along with a named clipper (it means nothing
    on its own), while ``cleaners`` is independent: cleanup gates apply whether
    or not the user picked a clipper.
    """
    if clipper_name:
        field_values["clipper"] = clipper_name
        if clipper_params:
            field_values["clipper_params"] = clipper_params
    if cleaners:
        field_values["cleaners"] = cleaners


def _apply_demo_media_type_fields(field_values: dict, converter_name: str, demo_info: dict) -> None:
    """Set ``media_type`` (and ``converter``) on *field_values* for a demo load.

    With a converter the resulting dataset has the converter's *target* type,
    not the demo's original type; without one it keeps the demo's native type.
    A demo of a type nothing embeds (documents) has no native dataset to keep,
    so a request that names no converter gets that type's default one: the
    pages, as images.
    """
    from vtscore.converters import default_converter_for, get_converter  # noqa: PLC0415

    if not converter_name:
        default = default_converter_for(demo_info.get("media_type", ""))
        converter_name = default.name if default is not None else ""
    if not converter_name:
        field_values["media_type"] = demo_info.get("media_type", "")
        return

    conv = get_converter(converter_name)
    field_values["media_type"] = conv.target_type if conv is not None else demo_info.get("media_type", "")
    field_values["converter"] = converter_name


@datasets_load_bp.route("/api/dataset/load-demo", methods=["POST"])
@datasets_load_bp.arguments(DatasetLoadDemoRequestSchema)
@datasets_load_bp.response(200, DatasetLoadStartedResponseSchema)
@datasets_load_bp.alt_response(400, description="Unknown demo dataset name, or invalid outputs.")
@datasets_load_bp.alt_response(500, description="The demo importer is unavailable.")
def load_demo_dataset_route(body: dict):
    """Load a demo dataset in a background thread.

    When a ``converter`` is specified, the demo data is loaded using its
    original media type, then converted to the converter's target type.
    The resulting dataset has the *target* type, not the demo's original
    type.

    With ``outputs``, the demo becomes several linked datasets instead, one
    per output (the photos and the faces cut out of them, say), through the
    multi-dataset pipeline the other import routes use.
    """
    dataset_name = body.get("name")
    embedder_name = body.get("embedder", "")
    clipper_name = body.get("clipper", "")
    clipper_params = body.get("clipper_params")
    converter_name = body.get("converter", "")
    user_dataset_name = (body.get("dataset_name") or "").strip()

    if not dataset_name or dataset_name not in DEMO_DATASETS:
        abort(400, message="Invalid dataset name")

    importer = get_importer("demo")
    if importer is None:
        abort(500, message="demo importer not available")

    demo_info = DEMO_DATASETS[dataset_name]
    field_values: dict = {"name": dataset_name}
    if user_dataset_name:
        field_values["dataset_name"] = user_dataset_name
    if _form_flag(body.get("build_projection")):
        field_values["build_projection"] = "true"
    if _form_flag(body.get("merge_near_duplicates")):
        field_values["merge_near_duplicates"] = "true"
    outputs = _demo_outputs_or_400(body.get("outputs"), demo_info.get("media_type", ""))
    if outputs:
        task_ids = _run_multi_output_load_in_background(
            importer,
            field_values,
            outputs,
            post_load=import_post_load(body.get("autofind")),
            on_finished=fire_dataset_imported,
        )
        return {"ok": True, "message": "Loading started", "task_id": task_ids[0], "task_ids": task_ids}
    # Inject media_type so the loading task exposes it to the frontend,
    # allowing the "guessed type" logic to consider in-progress loads.
    _apply_demo_media_type_fields(field_values, converter_name, demo_info)
    _apply_demo_clip_fields(field_values, clipper_name, clipper_params, body.get("cleaners"))
    if embedder_name:
        field_values["embedder"] = embedder_name
    demo_embedders = body.get("embedders")
    if demo_embedders:
        field_values["embedders"] = demo_embedders
    abort_if_semantic_only_embedders([embedder_name, *(_parse_embedder_list(demo_embedders) or [])])

    task_id = _run_importer_in_background(
        importer,
        field_values,
        post_load=import_post_load(body.get("autofind")),
        on_finished=fire_dataset_imported,
    )
    task_id = str(task_id) if task_id else ""
    return {"ok": True, "message": "Loading started", "task_id": task_id, "task_ids": [task_id] if task_id else []}


def _demo_outputs_or_400(raw: Any, demo_type: str) -> list[OutputSpec]:
    """Parse a demo load's ``outputs``; ``[]`` for a single-dataset load.

    A demo is one download of one media type, so every output reads that type
    alone: one source row, direct (the photos) or through one converter (the
    faces cut out of them).  Anything else is the caller's error.
    """
    try:
        outputs = parse_output_specs(raw)
    except ValueError as exc:
        abort(400, message=f"Invalid outputs: {exc}")
    for output in outputs:
        specs = output.source_specs
        if len(specs) != 1 or specs[0].source_type != demo_type:
            abort(400, message=f"Invalid outputs: each output of a {demo_type} demo reads one {demo_type} source row.")
        abort_if_semantic_only_embedders([output.embedder, *(output.embedders or [])])
    return outputs


@datasets_load_bp.route("/api/dataset/load-file", methods=["POST"])
@datasets_load_bp.response(200, DatasetLoadStartedResponseSchema)
@datasets_load_bp.alt_response(400, description="Multipart body is missing a file or no file is selected.")
def load_dataset_file():
    """Load a dataset from an uploaded pickle file."""
    if "file" not in request.files:
        abort(400, message="No file provided")

    file = request.files["file"]
    if not file.filename:
        abort(400, message="No file selected")

    from vtscore.plugins.uploads import BytesIOUploadedFile  # noqa: PLC0415

    importer = get_importer("pickle")
    # Read file contents before passing to background thread, since the
    # Flask FileStorage stream is only valid during the request lifecycle.
    # Wrap in BytesIOUploadedFile (not a raw io.BytesIO) so the value satisfies
    # the UploadedFile protocol the importer relies on: a bare BytesIO has no
    # ``.save()``, so the pickle importer's ``file_obj.save(temp_path)`` would
    # raise ``'_io.BytesIO' object has no attribute 'save'`` in the background
    # thread.
    uploaded = BytesIOUploadedFile(file.read(), file.filename)
    task_id = _run_importer_in_background(
        importer,
        {
            "file": uploaded,
            "build_projection": "true" if _form_flag(request.form.get("build_projection")) else "false",
        },
        post_load=import_post_load(request.form.get("autofind")),
        on_finished=fire_dataset_imported,
    )
    return {"ok": True, "message": "Loading started", "task_id": str(task_id) if task_id else ""}


@datasets_load_bp.route("/api/dataset/load-source", methods=["POST"])
@datasets_load_bp.arguments(DatasetLoadSourceRequestSchema)
@datasets_load_bp.response(200, DatasetLoadStartedResponseSchema)
@datasets_load_bp.alt_response(400, description="Unknown importer, unreloadable origin, or invalid path inside origin.")
def load_dataset_from_source(body: dict):
    """Reload a dataset from a stored source origin dict."""
    return _load_from_origin(body["source"])


def _confine_origin_field_paths(importer, field_values: dict) -> None:
    """Path-check every slash-bearing field value; rewrite the path fields.

    Values for the importer's *declared* path fields are replaced in place
    with the path the check approved, so the importer resolves them against
    the same anchor the check used (see
    :func:`~vtscore.security.path_validation.confine_server_filepath`).  The
    remaining slash-bearing values are only checked, never rewritten: this
    heuristic also sweeps up non-path strings (URLs and the like) that must
    not be turned into filesystem paths.

    A ``plugin_path`` field is skipped: its value names an entry in a tree
    the plugin serves, not a server file, so it is not this check's to judge
    (and the first import never checked it either).

    Aborts 400 when a value escapes the user's allowed directory.
    """
    base = _paths.get_file_access_base_dir()
    path_field_keys = {f.key for f in importer.fields if f.field_type in ("server_path", "folder")}
    plugin_path_keys = {f.key for f in importer.fields if f.field_type == "plugin_path"}
    for key, val in list(field_values.items()):
        if key in plugin_path_keys:
            continue
        if not isinstance(val, str) or ("/" not in val and "\\" not in val):
            continue
        try:
            confined = _paths.confine_server_filepath(val, base)
        except ValueError as exc:
            abort(400, message=str(exc))
        if key in path_field_keys:
            field_values[key] = confined


def _load_from_origin(source: dict):
    """Start loading a dataset from a raw origin dict (internal helper).

    Special pseudo-origins (``"dupe_set"``) are handled inline.
    All real importers (including ``"demo"``) are dispatched generically via
    :meth:`~DatasetImporter.reload_from_origin`.
    """
    importer_name = source.get("importer", "")

    # --- pseudo-origins (not real importers) ---

    if importer_name == "dupe_set":
        members = source.get("members", [])
        if members:
            member_origin = members[0].get("origin")
            if isinstance(member_origin, dict):
                return _load_from_origin(member_origin)
        abort(400, message="Cannot reload from dupe_set origin")

    # --- real importers: generic dispatch ---

    importer = get_importer(importer_name)
    if importer is None:
        abort(400, message=f"Unknown importer: {importer_name}")

    if not importer.can_reload_from_origin(source):
        abort(400, message=f"Cannot reload from {importer_name} origin (source not available)")

    field_values = importer.reload_from_origin(source)
    if field_values is None:
        abort(400, message=f"Cannot reload from {importer_name} origin")

    _confine_origin_field_paths(importer, field_values)

    task_id = _run_importer_in_background(importer, field_values)
    return {"ok": True, "message": "Loading started", "task_id": str(task_id) if task_id else ""}


@datasets_load_bp.route("/api/dataset/export")
@datasets_load_bp.alt_response(400, description="No dataset is currently loaded.")
@datasets_load_bp.alt_response(500, description="Dataset export failed unexpectedly.")
def export_dataset():
    """Export the current dataset to a pickle file.

    Success returns a binary ``application/octet-stream`` download; that
    body is left undescribed in the spec (mirroring the audio / video /
    image streaming routes in ``media/list.py``).
    """
    snap = snapshot_medias()
    if not snap:
        abort(400, message="No dataset loaded")

    try:
        # The Blur / Unblur overrides are folded into the file, since the
        # dataset's sidecar stays behind on the server: importing it restores them.
        dataset_bytes = export_dataset_to_file(snap, blur_overrides=blur_overrides(get_active_context()))
        return send_file(
            io.BytesIO(dataset_bytes),
            mimetype="application/octet-stream",
            download_name="vtsearch_dataset.pkl",
            as_attachment=True,
        )
    except Exception as exc:
        import logging

        logging.getLogger(__name__).exception("Dataset export failed")
        abort(500, message=f"Dataset export failed: {format_exception_detail(exc)}")


@datasets_load_bp.route("/api/dataset/clear", methods=["POST"])
@datasets_load_bp.response(200, DatasetClearResponseSchema)
@datasets_load_bp.alt_response(400, description="X-Dataset-Id header missing.")
@require_dataset_header
def clear_dataset_route():
    """Clear the request-scoped dataset from memory.

    Uses the ``X-Dataset-Id`` header (via ``get_active_context()``) to
    determine which dataset to clear.  The header is required: without it
    the active context is the request-missing sentinel, whose truthy id
    ``"__request_missing__"`` made the old emptiness check silently
    "clear" a dataset that doesn't exist (and the sentinel's frozen
    containers rule out a meaningful global-clear fallback inside a
    request), so a header-less clear is rejected loudly instead.
    """
    ctx = get_active_context()
    unregister_context(ctx.dataset_id)
    _reg_remove_loaded(ctx.dataset_id)
    return {"ok": True}
