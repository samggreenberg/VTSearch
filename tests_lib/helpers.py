"""Shared test helpers for the VTSearch test suite."""

from __future__ import annotations

import io
import re
import struct
import wave
from pathlib import Path
from vtscore.utils.hashing import content_md5


# ---------------------------------------------------------------------------
# WAV generation helpers
# ---------------------------------------------------------------------------


def make_wav_bytes(frequency: float = 440.0, duration: float = 0.1) -> bytes:
    """Generate a WAV file using the application's audio generator.

    Supports variable ``frequency`` and ``duration``; useful when tests
    need multiple distinct WAV files (e.g. different frequencies per media).
    """
    from vtscore.media.audio.audio_generator import generate_wav  # noqa: PLC0415

    return generate_wav(frequency, duration)


def make_raw_wav_bytes() -> bytes:
    """Create a minimal valid WAV file (100 zero-samples) in memory.

    Lighter weight than :func:`make_wav_bytes`; does not depend on the
    ``vtscore.media.audio.audio_generator`` module.
    """
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        samples = struct.pack("<" + "h" * 100, *([0] * 100))
        wf.writeframes(samples)
    return buf.getvalue()


def make_wav_file(tmp_dir: Path, name: str, frequency: float = 440.0) -> Path:
    """Write a WAV file to ``tmp_dir / name`` and return its path."""
    p = tmp_dir / name
    p.write_bytes(make_wav_bytes(frequency))
    return p


# ---------------------------------------------------------------------------
# Dataset pickle helpers
# ---------------------------------------------------------------------------


def make_dataset_file(tmp_path, clips_dict, name: str = "dataset.pkl") -> Path:
    """Export a medias dict to a pickle file and return the path."""
    from vtscore.datasets.loader import export_dataset_to_file  # noqa: PLC0415

    pkl_bytes = export_dataset_to_file(clips_dict)
    dataset_path = tmp_path / name
    dataset_path.write_bytes(pkl_bytes)
    return dataset_path


# ---------------------------------------------------------------------------
# Non-audio media helpers (for multi-media test fixtures)
# ---------------------------------------------------------------------------


def make_png_bytes(width: int = 16, height: int = 16, color: tuple = (128, 64, 200)) -> bytes:
    """Produce a valid PNG byte string for a solid-color image.

    Falls back to a minimal handcrafted 1×1 PNG if Pillow is unavailable so
    the helpers are still usable in slim test environments.
    """
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError:
        # 1×1 magenta PNG (fixed bytes)
        return bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
            "0000000d49444154789c63f8cf00000003000100" + "5cdd3a7d" + "0000000049454e44ae426082"
        )
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def make_minimal_mp4_bytes() -> bytes:
    """Return a tiny (not a real video) MP4 byte string suitable for testing.

    Has the ftyp header so basic probes recognise the container.  This is NOT a
    playable video; it exists so code that inspects file headers works.
    """
    # ftyp box: size=32, type='ftyp', major_brand='isom', minor_version=0x200,
    # compat='isom','iso2','avc1','mp41'
    return (
        b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2avc1mp41" + b"\x00\x00\x00\x08free"  # padding
    )


def make_image_media(media_id: int, embedding_dim: int = 512) -> dict:
    """Build a test image media dict with a solid-color PNG and fake embedding."""

    import numpy as np  # noqa: PLC0415

    color = ((media_id * 37) % 256, (media_id * 53) % 256, (media_id * 71) % 256)
    img = make_png_bytes(color=color)
    rng = np.random.RandomState(media_id)
    return {
        "id": media_id,
        "media_type": "image",
        "embedder": "siglip",
        "width": 16,
        "height": 16,
        "file_size": len(img),
        "md5": content_md5(img),
        "embeddings": {"siglip": rng.randn(embedding_dim).astype("float32")},
        "media_bytes": img,
        "filename": f"image_{media_id}.png",
        "category": "test-image",
        "origin": {"importer": "test", "params": {}},
        "origin_name": f"image_{media_id}.png",
    }


def make_text_media(media_id: int, embedding_dim: int = 512) -> dict:
    """Build a test text media dict with a short string and fake embedding."""

    import numpy as np  # noqa: PLC0415

    content = f"test text document number {media_id}"
    rng = np.random.RandomState(media_id + 1000)
    return {
        "id": media_id,
        "media_type": "text",
        "embedder": "e5",
        "word_count": len(content.split()),
        "character_count": len(content),
        "file_size": len(content.encode()),
        "md5": content_md5(content.encode()),
        "embeddings": {"e5": rng.randn(embedding_dim).astype("float32")},
        "media_string": content,
        "filename": f"text_{media_id}.txt",
        "category": "test-text",
        "origin": {"importer": "test", "params": {}},
        "origin_name": f"text_{media_id}.txt",
    }


def make_video_media(media_id: int, embedding_dim: int = 512) -> dict:
    """Build a test video media dict with a minimal MP4 header and fake embedding."""

    import numpy as np  # noqa: PLC0415

    mp4 = make_minimal_mp4_bytes()
    rng = np.random.RandomState(media_id + 2000)
    return {
        "id": media_id,
        "media_type": "video",
        "embedder": "xclip",
        "duration": 1.0,
        "file_size": len(mp4),
        "md5": content_md5(mp4),
        "embeddings": {"xclip": rng.randn(embedding_dim).astype("float32")},
        "media_bytes": mp4,
        "filename": f"video_{media_id}.mp4",
        "category": "test-video",
        "origin": {"importer": "test", "params": {}},
        "origin_name": f"video_{media_id}.mp4",
    }


def setup_trainable_model_in_registry(name, good_ids, bad_ids, snap, media_type="audio", embedder_type=""):
    """Build a detector on disk + register it.  Returns its registry id.

    Writes ``<get_detectors_dir()>/<name>.json`` with a labelset built
    from *good_ids* and *bad_ids* using *snap* as the medias source, and
    registers the model so ``/api/detectors/registry`` lists it.  *embedder_type*
    locks the detector's embedder type (``"semantic"``, ``"patch_semantic"``,
    ``"structural"``); left empty (default) for a legacy/typeless detector.
    """
    from vtscore.datasets.labelset import LabelSet  # noqa: PLC0415
    from vtscore.detectors.registry import register_detector  # noqa: PLC0415
    from vtscore.detectors.store import _detector_path, _write_detector  # noqa: PLC0415

    good_votes_dict = {k: None for k in good_ids}
    bad_votes_dict = {k: None for k in bad_ids}
    labelset = LabelSet.from_clips_and_votes(snap, good_votes_dict, bad_votes_dict, expand_dupes=False)

    data = {
        "name": name,
        "text_query": "",
        "media_example": "",
        "media_type": media_type,
        "examples": [],
        "labelset": labelset.to_dict(),
    }
    if embedder_type:
        data["embedder_type"] = embedder_type
    _write_detector(_detector_path(name), data)

    entry = register_detector(name=name, media_type=media_type, num_training=len(labelset))
    return entry["id"]


# ---------------------------------------------------------------------------
# Mock embedder helpers
# ---------------------------------------------------------------------------


def wire_mock_progress_scope(emb):
    """Give a ``MagicMock`` embedder a working ``progress_scope``.

    Production code redirects an embedder's progress through
    :meth:`~vtscore.media.embedder.MediaEmbedder.progress_scope` (thread-scoped,
    so concurrent dataset loads sharing the singleton embedder can't cross
    wires).  A bare ``MagicMock`` answers that call with another mock that
    enters and exits without ever touching ``_on_progress``, so a mock whose
    bulk/load hook reads ``self._on_progress`` would see its own stub instead of
    the caller's tracker.  This installs the real set-then-restore contract.

    Returns *emb* so it can wrap a factory call.
    """
    import contextlib  # noqa: PLC0415

    @contextlib.contextmanager
    def _scope(callback):
        prev = emb._on_progress
        emb._on_progress = callback
        try:
            yield
        finally:
            emb._on_progress = prev

    emb.progress_scope = _scope
    return emb


def register_declining_embedder(monkeypatch, name: str, media_type: str, decline: set[str]):
    """Register a ``MagicMock`` embedder as *name* that reads no media named in *decline*.

    Stands in for an embedder plugin meeting files it cannot decode, so a load
    really drops those items (by ``origin_name``) and embeds the rest.  The
    registration is undone with *monkeypatch*.  Returns the embedder.
    """
    import unittest.mock as mock  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from vtscore import media  # noqa: PLC0415

    emb = mock.MagicMock()
    emb.name = name
    emb.display_name = name.upper()
    emb.media_type_id = media_type
    emb._model = True
    emb.supports_text = False
    emb.supports_patch_regions = False
    emb.supports_geometric_verification = False
    emb.embedding_dim = None
    emb.embed_media_bulk.side_effect = lambda medias: [
        None if m.get("origin_name") in decline else np.ones(8, dtype=np.float32) for m in medias
    ]
    monkeypatch.setitem(media._embedder_registry, name, emb)
    return emb


# ---------------------------------------------------------------------------
# Progress helpers
# ---------------------------------------------------------------------------


def current_loading_progress() -> dict:
    """Return the dataset-load snapshot a client would currently be watching.

    Stands in for the removed ``vtscore.concurrency.progress.get_progress()``:
    the first active loading task if one is running, else the first task still
    carrying an error, else an idle stub.  Tests use it to assert on "the"
    in-flight load without having to thread its task id through.

    Unlike the old free function there is no global singleton behind it — the
    per-task registry is the only progress there is.
    """
    from vtscore.concurrency.progress import loading_tasks  # noqa: PLC0415

    tasks = loading_tasks.list_tasks()
    active = [t for t in tasks if t.get("status") != "idle"]
    if active:
        return active[0]
    errored = [t for t in tasks if t.get("error")]
    if errored:
        return errored[0]
    return {"status": "idle", "message": "", "current": 0, "total": 0, "error": None}


# ---------------------------------------------------------------------------
# Requirements-file helpers
# ---------------------------------------------------------------------------

#: ``-r other.txt`` / ``--requirement other.txt``: pip installs that file too.
_REQUIREMENT_INCLUDE = re.compile(r"^(?:-r|--requirement)[\s=]+(\S+)")


def normalise_requirement_name(name: str) -> str:
    """A distribution name in PEP 503 normal form: ``"imageio_ffmpeg"`` -> ``"imageio-ffmpeg"``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_packages(path: Path) -> set[str]:
    """Every package installing the requirements file *path* gets, following its ``-r`` includes.

    A per-media-type LabBench file (``labbench-audio.txt``) is the shared core
    plus that type's deps, so it is judged on what pip actually installs.
    Names come back normalised (:func:`normalise_requirement_name`).
    """
    pkgs: set[str] = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        include = _REQUIREMENT_INCLUDE.match(line)
        if include:
            pkgs |= requirement_packages(path.parent / include.group(1))
            continue
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        name = re.split(r"[>=<!;\[\]]", line)[0].strip()
        if name:
            pkgs.add(normalise_requirement_name(name))
    return pkgs
