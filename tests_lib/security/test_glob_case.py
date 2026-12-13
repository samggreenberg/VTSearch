"""The folder-scan glob helpers match file names regardless of case (#5782).

``fnmatch.fnmatch`` is case-sensitive on POSIX, so ``*.jpg`` used to miss
``PHOTO.JPG`` and a folder straight off a camera imported partly or not at
all.  ``case_sensitive=True`` keeps an exact-case match available.
"""

from __future__ import annotations

import pytest

from vtscore.security.path_validation import (
    glob_top_level,
    iter_glob_top_level,
    iter_rglob_follow_symlinks,
    rglob_follow_symlinks,
)

_RECURSIVE = [
    pytest.param(rglob_follow_symlinks, id="rglob"),
    pytest.param(lambda root, pattern, **kw: list(iter_rglob_follow_symlinks(root, pattern, **kw)), id="iter_rglob"),
]
_TOP_LEVEL = [
    pytest.param(glob_top_level, id="top_level"),
    pytest.param(lambda root, pattern, **kw: list(iter_glob_top_level(root, pattern, **kw)), id="iter_top_level"),
]


@pytest.fixture
def mixed_case_folder(tmp_path):
    for name in ("A.JPG", "b.jpg", "c.Jpg", "d.png", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "E.JPG").write_bytes(b"x")
    return tmp_path


@pytest.mark.parametrize("scan", _RECURSIVE + _TOP_LEVEL)
def test_extension_matches_in_any_case(mixed_case_folder, scan):
    names = {p.name for p in scan(mixed_case_folder, "*.jpg")}
    assert {"A.JPG", "b.jpg", "c.Jpg"} <= names
    assert "d.png" not in names and "notes.txt" not in names


@pytest.mark.parametrize("scan", _RECURSIVE)
def test_recursive_scan_finds_uppercase_in_subfolders(mixed_case_folder, scan):
    assert "E.JPG" in {p.name for p in scan(mixed_case_folder, "*.jpg")}


@pytest.mark.parametrize("scan", _TOP_LEVEL)
def test_top_level_scan_stays_top_level(mixed_case_folder, scan):
    assert "E.JPG" not in {p.name for p in scan(mixed_case_folder, "*.jpg")}


@pytest.mark.parametrize("scan", _RECURSIVE + _TOP_LEVEL)
def test_uppercase_pattern_matches_lowercase_names(mixed_case_folder, scan):
    assert "b.jpg" in {p.name for p in scan(mixed_case_folder, "*.JPG")}


@pytest.mark.parametrize("scan", _RECURSIVE + _TOP_LEVEL)
def test_case_sensitive_matches_exact_case_only(mixed_case_folder, scan):
    names = {p.name for p in scan(mixed_case_folder, "*.jpg", case_sensitive=True)}
    assert names == {"b.jpg"}


@pytest.mark.parametrize("scan", _RECURSIVE + _TOP_LEVEL)
def test_character_class_ignores_case(mixed_case_folder, scan):
    """A ``[...]`` class folds case too, as ``Path.glob(case_sensitive=False)`` does."""
    names = {p.name for p in scan(mixed_case_folder, "[a-c].jpg")}
    assert names == {"A.JPG", "b.jpg", "c.Jpg"}
