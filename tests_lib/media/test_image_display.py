"""Library-tier tests for :mod:`vtscore.media.image.display`.

A TIFF (or any format Pillow reads and browsers do not) used to reach the main
canvas as its raw bytes, which Chrome cannot decode: the ``<img>`` painted the
broken-image glyph and its filename instead of the picture (#5771).
:func:`browser_display_bytes` re-encodes such a source as a PNG and leaves
every browser format alone.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vtscore.media.image.display import browser_display_bytes, to_eight_bit
from vtscore.media.image.thumbnail import make_image_thumbnail


def _encode(img: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def _decode(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return img


_RED = Image.new("RGB", (64, 48), (200, 40, 40))


class TestBrowserFormatsPassThrough:
    @pytest.mark.parametrize("fmt", ["JPEG", "PNG", "GIF", "WEBP", "BMP", "ICO"])
    def test_browser_format_needs_no_stand_in(self, fmt):
        assert browser_display_bytes(_encode(_RED, fmt)) is None

    def test_avif_needs_no_stand_in(self):
        # Pillow only writes AVIF where its codec is built in; browsers draw it
        # either way, so this case checks the format list, not the fast path.
        try:
            data = _encode(_RED, "AVIF")
        except (KeyError, OSError):
            pytest.skip("this Pillow build cannot write AVIF")
        assert browser_display_bytes(data) is None

    def test_svg_is_left_for_the_browser(self):
        # Pillow cannot read an SVG, but a browser draws one.
        assert browser_display_bytes(b'<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>') is None

    def test_unreadable_bytes_are_left_alone(self):
        assert browser_display_bytes(b"NOT-AN-IMAGE" * 4) is None


class TestStandIn:
    def test_tiff_becomes_a_png_of_the_same_pixels(self):
        result = browser_display_bytes(_encode(_RED, "TIFF"))
        assert result is not None
        data, mimetype = result
        assert mimetype == "image/png"
        out = _decode(data)
        assert out.format == "PNG"
        assert out.size == (64, 48)
        assert out.convert("RGB").getpixel((0, 0)) == (200, 40, 40)

    def test_netpbm_becomes_a_png(self):
        result = browser_display_bytes(_encode(_RED, "PPM"))
        assert result is not None
        assert _decode(result[0]).size == (64, 48)

    def test_stand_in_is_deterministic(self):
        # The route's ETag hashes the bytes it serves, so the same source must
        # give the same stand-in on every request or a 304 could never match.
        tiff = _encode(_RED, "TIFF")
        assert browser_display_bytes(tiff) == browser_display_bytes(tiff)

    def test_transparency_survives(self):
        result = browser_display_bytes(_encode(Image.new("RGBA", (8, 8), (10, 20, 30, 40)), "TIFF"))
        assert result is not None
        out = _decode(result[0])
        assert out.mode == "RGBA"
        assert out.getpixel((0, 0)) == (10, 20, 30, 40)

    def test_cmyk_becomes_rgb(self):
        result = browser_display_bytes(_encode(Image.new("CMYK", (8, 8), (0, 255, 255, 0)), "TIFF"))
        assert result is not None
        out = _decode(result[0])
        assert out.mode == "RGB"
        assert out.getpixel((0, 0)) == (255, 0, 0)

    def test_sixteen_bit_is_scaled_not_clipped(self):
        samples = np.full((8, 8), 40000, dtype=np.uint16)
        result = browser_display_bytes(_encode(Image.fromarray(samples), "TIFF"))
        assert result is not None
        assert _decode(result[0]).convert("L").getpixel((0, 0)) == 40000 >> 8

    def test_exif_orientation_is_applied(self):
        # Orientation 6 swaps the axes, as the media's stored width/height do.
        sideways = Image.new("RGB", (40, 20), (0, 0, 255))
        exif = sideways.getexif()
        exif[274] = 6
        result = browser_display_bytes(_encode(sideways, "TIFF", exif=exif))
        assert result is not None
        assert _decode(result[0]).size == (20, 40)


class TestToEightBit:
    def test_other_modes_are_returned_unchanged(self):
        assert to_eight_bit(_RED) is _RED

    @pytest.mark.parametrize("value", [0, 255, 256, 40000, 65535])
    def test_sixteen_bit_maps_full_range(self, value):
        img = Image.fromarray(np.full((2, 2), value, dtype=np.uint16))
        assert img.mode.startswith("I;16")
        out = to_eight_bit(img)
        assert out.mode == "L"
        assert out.getpixel((0, 0)) == value >> 8

    def test_thirty_two_bit_is_clipped_to_the_sixteen_bit_range(self):
        img = Image.fromarray(np.array([[-5, 70000]], dtype=np.int32))
        assert img.mode == "I"
        out = to_eight_bit(img)
        assert out.getpixel((0, 0)) == 0
        assert out.getpixel((1, 0)) == 255

    def test_thumbnail_of_a_sixteen_bit_scan_is_not_white(self):
        # The grid tile and the main canvas agree on a 16-bit image.
        samples = np.full((32, 32), 20000, dtype=np.uint16)
        result = make_image_thumbnail(_encode(Image.fromarray(samples), "TIFF"))
        assert result is not None
        pixel = _decode(result[0]).convert("L").getpixel((0, 0))
        assert isinstance(pixel, int)
        assert abs(pixel - (20000 >> 8)) <= 2  # JPEG rounding


class TestTiffIsAnImageFile:
    """A folder of TIFFs imports as images (#5771): the media type claims the
    extensions, and ingest reads their size and makes their thumbnail."""

    @pytest.mark.parametrize("ext", [".tif", ".tiff", ".TIF"])
    def test_the_image_type_claims_the_extension(self, ext):
        from vtscore.media import get_by_extension

        found = get_by_extension(ext)
        assert found is not None
        assert found.type_id == "image"

    def test_ingest_reads_a_tiff(self):
        from vtscore.media.image.media_type import ImageMediaType

        data = ImageMediaType().load_media_data(Path("scan.tif"), _encode(_RED, "TIFF"))
        assert (data["width"], data["height"]) == (64, 48)
        assert data["thumbnail_bytes"]
