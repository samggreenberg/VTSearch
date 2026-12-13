"""The converter source scan takes any extension case, once per file (#5782)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vtscore.converters.runner import _scan_source_files


@pytest.fixture
def clips(tmp_path):
    for name in ("CLIP.MP4", "b.mp4", "c.avi", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    return tmp_path


@pytest.mark.parametrize("recursive", [True, False])
def test_source_scan_takes_uppercase_extensions(clips, recursive):
    video = SimpleNamespace(file_extensions=["*.mp4", "*.avi"])

    assert [p.name for p in _scan_source_files(clips, video, recursive)] == ["CLIP.MP4", "b.mp4", "c.avi"]


@pytest.mark.parametrize("recursive", [True, False])
def test_source_scan_lists_each_file_once(clips, recursive):
    """Patterns differing only in case now both match a file; it is still listed once."""
    video = SimpleNamespace(file_extensions=["*.mp4", "*.MP4", "*.avi"])

    assert [p.name for p in _scan_source_files(clips, video, recursive)] == ["CLIP.MP4", "b.mp4", "c.avi"]
