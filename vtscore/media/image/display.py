"""Give images a browser cannot draw a stand-in it can.

Every image keeps its source bytes untouched, and for the formats the web
knows (JPEG, PNG, GIF, WebP, BMP, ICO, AVIF, SVG) the full-size image route
serves them exactly as they are.  Pillow reads far more than browsers draw,
though: a TIFF, a Netpbm file or a JPEG 2000 imports, embeds and thumbnails
without complaint (all of that decodes on the server) and then reaches an
``<img>`` that cannot decode it, which paints the broken-image glyph and the
element's ``alt`` text where the picture should be (#5771).

:func:`browser_display_bytes` is the fix for that last step: the same pixels,
upright, re-encoded as a lossless PNG.  It is a pure function of the source
bytes, so a caller that serves it under an ``ETag`` over the result gets the
same tag on every request.

:func:`to_eight_bit` is the one piece of decoding policy it shares with the
thumbnailer: 16-bit integer images (scientific TIFFs, 16-bit PNGs) are scaled
to 8 bits rather than clipped, which is what Pillow's own ``convert`` does and
which turns all but the darkest such image white.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

#: Pillow format names that every desktop browser VTSearch supports draws in an
#: ``<img>``.  ``MPO`` is a multi-picture JPEG (some cameras' default), which a
#: browser shows as its first picture.
BROWSER_FORMATS = frozenset({"JPEG", "MPO", "PNG", "GIF", "WEBP", "BMP", "ICO", "AVIF"})

#: Modes a PNG holds as they are, so the stand-in needs no conversion for them.
_PNG_MODES = frozenset({"1", "L", "LA", "P", "RGB", "RGBA"})

#: zlib level for the stand-in.  Level 1 encodes a 12-megapixel photo about
#: three times faster than the default (6) for a file about an eighth larger.
#: The route answers a person waiting on the main canvas, and the browser
#: caches the result for a day, so speed is the better half of that trade.
_PNG_COMPRESS_LEVEL = 1


def _is_browser_format(head: bytes) -> bool:
    """Whether *head* starts with the magic number of a format browsers draw.

    The fast path, which covers nearly every image there is without asking
    Pillow to parse a header.  A ``False`` here proves nothing: ICO and AVIF,
    say, are checked by :func:`browser_display_bytes` from Pillow's reading.
    """
    return (
        head[:3] == b"\xff\xd8\xff"  # JPEG (and MPO)
        or head[:8] == b"\x89PNG\r\n\x1a\n"
        or head[:6] in (b"GIF87a", b"GIF89a")
        or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")
        or head[:2] == b"BM"
    )


def to_eight_bit(img: "Image.Image") -> "Image.Image":
    """Return *img* with 16-bit integer samples scaled to 8 bits.

    Modes ``I;16`` (and its byte-order variants) and ``I`` become ``L``, each
    sample divided by 256 so the image's full range maps onto 0-255, the way a
    browser draws a 16-bit PNG.  ``I`` is 32 bits wide, but Pillow uses it for
    16-bit data, so values are clipped to 0-65535 first.  Every other mode is
    returned as the same object, so callers can go on to ``convert`` it as
    before.  Pillow's own ``convert("L")`` would clip at 255 instead.
    """
    if img.mode != "I" and not img.mode.startswith("I;16"):
        return img
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    samples = np.asarray(img).astype(np.int64)
    return Image.fromarray((np.clip(samples, 0, 65535) >> 8).astype(np.uint8), mode="L")


def browser_display_bytes(data: bytes) -> tuple[bytes, str] | None:
    """Return ``(png_bytes, "image/png")`` for an image a browser cannot draw.

    ``None`` means *serve the source as it is*: either it is already in one of
    :data:`BROWSER_FORMATS`, or Pillow cannot read it either.  The second case
    covers an SVG, which browsers draw and Pillow does not, as well as a
    corrupt file, which nothing here can rescue.

    The stand-in is the image's first frame, rotated to its EXIF display
    orientation (so it agrees with the media's stored ``width``/``height``,
    which are upright too) and decoded within the usual pixel budget
    (:data:`~vtscore.config.MAX_DECODE_PIXELS`), so an enormous scan is
    downsampled rather than materialised at full size a second time.
    Transparency survives; colour spaces a PNG cannot hold (CMYK, YCbCr, LAB)
    become RGB.
    """
    if _is_browser_format(bytes(data[:16])):
        return None

    from vtscore.media.image.decode import decode_bounded, open_image  # noqa: PLC0415

    try:
        with open_image(data) as probe:
            if probe.format in BROWSER_FORMATS:
                return None
    except Exception:
        return None

    try:
        decoded, _scale = decode_bounded(data)
        with decoded:
            img = to_eight_bit(decoded)
            if img.mode not in _PNG_MODES:
                img = img.convert("RGBA" if img.has_transparency_data else "RGB")
            out = io.BytesIO()
            img.save(out, format="PNG", compress_level=_PNG_COMPRESS_LEVEL)
            return out.getvalue(), "image/png"
    except Exception:
        return None
