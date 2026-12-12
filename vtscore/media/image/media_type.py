"""Image media type - JPEG/PNG/GIF/BMP/WEBP/TIFF files."""

from __future__ import annotations

from pathlib import Path


from vtscore.media.base import (
    MediaResponse,
    MediaType,
    ProgressCallback,
    _noop_progress,
)
from vtscore.media.image.demo._demo_sources import build_demo_datasets, load_demo_source


_IMAGE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


class ImageMediaType(MediaType):
    """Handles image medias - file import, HTTP serving, and demo datasets.

    Embedding is handled by :class:`~vtscore.media.image.embedders.embedder_siglip.ImageSiglipEmbedder`.
    """

    #: Images render a downscaled thumbnail: a browsable-thumbnail type.
    has_thumbnail = True

    def __init__(self) -> None:
        self._on_progress: ProgressCallback = _noop_progress

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    @property
    def type_id(self) -> str:
        return "image"

    @property
    def name(self) -> str:
        return "Image"

    @property
    def icon(self) -> str:
        return "image"

    # ------------------------------------------------------------------
    # File import
    # ------------------------------------------------------------------

    @property
    def file_extensions(self) -> list:
        # TIFF imports, embeds and thumbnails through Pillow like the rest; no
        # browser draws one, so the full-size image route serves it as a PNG
        # (``vtscore.media.image.display``, #5771).
        return ["*.jpg", "*.jpeg", "*.png", "*.gif", "*.bmp", "*.webp", "*.tif", "*.tiff"]

    @property
    def folder_import_name(self) -> str:
        return "image"

    @property
    def dir_key(self) -> str:
        return "image_dir"

    @property
    def pickle_extra_fields(self) -> list[str]:
        return ["width", "height", "thumbnail_bytes"]

    # ------------------------------------------------------------------
    # Display metadata
    # ------------------------------------------------------------------

    def display_metadata(self, media: dict) -> dict:
        result: dict = {}
        cat = media.get("category")
        if cat and cat not in ("unknown", "custom"):
            result["Category"] = cat
        w, h = media.get("width"), media.get("height")
        if w and h:
            result["Dimensions"] = f"{w}×{h}"
        fs = media.get("file_size")
        if fs:
            result["File Size"] = fs
        result.update({k: v for k, v in super().display_metadata(media).items() if k not in result})
        return result

    # ------------------------------------------------------------------
    # Viewer
    # ------------------------------------------------------------------

    @property
    def loops(self) -> bool:
        return False

    # ------------------------------------------------------------------
    # Demo datasets
    # ------------------------------------------------------------------

    @property
    def demo_datasets(self) -> list:
        return build_demo_datasets()

    def load_demo_source(
        self,
        source,
        categories,
        slice_start,
        slice_end,
        clips,
        on_progress=None,
        embedder=None,
        slice_frac_start=None,
        slice_frac_end=None,
        **kwargs,
    ):
        return load_demo_source(
            source,
            categories,
            slice_start,
            slice_end,
            clips,
            on_progress=on_progress,
            embedder=embedder,
            slice_frac_start=slice_frac_start,
            slice_frac_end=slice_frac_end,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Clip data
    # ------------------------------------------------------------------

    def load_media_data(self, file_path: Path, media_bytes: bytes | None = None) -> dict:
        from vtscore.media.image.decode import upright_size  # noqa: PLC0415
        from vtscore.media.image.thumbnail import make_image_thumbnail  # noqa: PLC0415

        if media_bytes is None:
            with open(file_path, "rb") as f:
                media_bytes = f.read()
        try:
            # Header-only read, and the bomb ceiling is lifted, so an enormous
            # source reports its true dimensions instead of being refused.
            # These are the *displayed* dimensions: the stored bytes are the
            # untouched original, but every decode applies EXIF orientation, so
            # a portrait photo shot sideways must report portrait here or the
            # crop/clip boxes expressed against these numbers land rotated.
            width, height = upright_size(media_bytes)
        except Exception:
            width, height = None, None
        # Precompute the grid/list thumbnail at ingest so the request path
        # streams it without re-decoding the full-resolution original on every
        # cold fetch (e.g. each fresh browse-canvas zoom).  Undecodable sources
        # (SVG, corrupt files) yield None and fall back to request-time
        # generation in the thumbnail route.
        thumb = make_image_thumbnail(media_bytes)
        return {
            "media_bytes": media_bytes,
            "duration": 0,
            "width": width,
            "height": height,
            "thumbnail_bytes": thumb[0] if thumb is not None else None,
        }

    def ensure_thumbnail_bytes(self, media: dict) -> bytes | None:
        """Build the grid/browse thumbnail from the media's resolvable bytes.

        Mirrors what :meth:`load_media_data` computes at ingest, for media that
        had no file to read then (archive members).  The source bytes are
        released as soon as the thumbnail and dimensions are extracted, so a
        warm-up over a multi-GB shard holds one member at a time.
        """
        thumb = media.get("thumbnail_bytes")
        if thumb:
            return thumb
        from vtscore.media.image.decode import upright_size  # noqa: PLC0415
        from vtscore.media.image.thumbnail import make_image_thumbnail  # noqa: PLC0415

        data = self._resolve_media_bytes(media)
        if not data:
            return None
        if media.get("width") is None or media.get("height") is None:
            try:
                # Header-only read with the bomb ceiling lifted, mirroring
                # load_media_data: dimensions are EXIF-upright.
                media["width"], media["height"] = upright_size(data)
            except Exception:
                pass
        result = make_image_thumbnail(data)
        if result is None:
            return None
        media["thumbnail_bytes"] = result[0]
        return result[0]

    # ------------------------------------------------------------------
    # HTTP serving
    # ------------------------------------------------------------------

    def media_response(self, media: dict) -> MediaResponse:
        filename = media.get("filename", "")
        ext = Path(filename).suffix.lower() if filename else ".jpg"
        mimetype = _IMAGE_MIME_TYPES.get(ext, "image/jpeg")
        data = self._resolve_media_bytes(media)
        if data is None:
            return MediaResponse(data=b"", mimetype=mimetype, download_name=f"media_{media['id']}{ext}")
        return MediaResponse(
            data=data,
            mimetype=mimetype,
            download_name=f"media_{media['id']}{ext}",
        )
