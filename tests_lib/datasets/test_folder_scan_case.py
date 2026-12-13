"""Folder imports take media files whatever the case of their extension (#5782).

Cameras, phones and scanners write ``PHOTO.JPG``, ``SCAN.TIF`` and
``CLIP.MP4``; the folder scan used to match ``*.jpg`` case-sensitively on
POSIX and silently left those files out.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vtscore.datasets.archive import find_archives
from vtscore.datasets.loader_folder import _iter_media_files, _resolve_folder_load_inputs, _scan_patterns


def _touch(folder, *names):
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


@pytest.mark.parametrize(
    "media_type,names",
    [
        ("image", ["PHOTO.JPG", "SCAN.TIF", "Shot.Jpeg", "small.png", "sub/NESTED.JPG"]),
        ("video", ["CLIP.MP4", "clip.mov", "sub/NESTED.MP4"]),
        ("audio", ["SONG.WAV", "take.mp3", "sub/NESTED.WAV"]),
    ],
)
def test_folder_import_finds_every_case(tmp_path, media_type, names):
    _touch(tmp_path, *names, "README.TXT")

    _mt, media_files, total = _resolve_folder_load_inputs(tmp_path, media_type, True, None, None, None)

    assert sorted(p.relative_to(tmp_path).as_posix() for p in media_files) == sorted(names)
    assert total == len(names)


def test_folder_of_only_uppercase_files_is_not_empty(tmp_path):
    """The whole-folder case from the issue: before the fix this raised "No image files found"."""
    _touch(tmp_path, "IMG_0001.JPG", "IMG_0002.JPG")

    _mt, media_files, _total = _resolve_folder_load_inputs(tmp_path, "image", False, None, None, None)

    assert sorted(p.name for p in media_files) == ["IMG_0001.JPG", "IMG_0002.JPG"]


_BOTH_CASES = SimpleNamespace(file_extensions=["*.jpg", "*.JPG", "*.png"])


def test_scan_patterns_drop_case_duplicates_in_order():
    assert _scan_patterns(_BOTH_CASES) == ["*.jpg", "*.png"]


@pytest.mark.parametrize("recursive", [True, False])
def test_streamed_scan_lists_each_file_once(tmp_path, recursive):
    """A type listing ``*.jpg`` and ``*.JPG`` must not import a file twice."""
    _touch(tmp_path, "A.JPG", "b.jpg", "c.png")

    names = [p.name for p in _iter_media_files(tmp_path, _BOTH_CASES, recursive)]

    assert sorted(names) == ["A.JPG", "b.jpg", "c.png"]


def test_materialised_scan_lists_each_file_once(tmp_path, monkeypatch):
    import vtscore.media  # noqa: PLC0415

    monkeypatch.setattr(vtscore.media, "get_by_folder_name", lambda _name: _BOTH_CASES)
    _touch(tmp_path, "A.JPG", "b.jpg", "c.png")

    _mt, media_files, total = _resolve_folder_load_inputs(tmp_path, "image", True, None, None, None)

    assert sorted(p.name for p in media_files) == ["A.JPG", "b.jpg", "c.png"]
    assert total == 3


def test_find_archives_takes_uppercase_suffixes(tmp_path):
    _touch(tmp_path, "PHOTOS.ZIP", "sub/Backup.TAR.GZ", "notes.txt")

    assert {p.name for p in find_archives(tmp_path, recursive=True)} == {"PHOTOS.ZIP", "Backup.TAR.GZ"}
