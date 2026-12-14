"""``get_by_extension`` ignores the case of the extension and of the type's globs (#5782)."""

from __future__ import annotations

from types import SimpleNamespace

import vtscore.media
from vtscore.media import get_by_extension


def test_uppercase_extension_finds_the_type():
    found = get_by_extension(".JPG")
    assert found is not None
    assert found.type_id == "image"


def test_a_type_listing_an_uppercase_glob_is_found(monkeypatch):
    shouty = SimpleNamespace(type_id="shouty", file_extensions=["*.XYZ"])
    monkeypatch.setattr(vtscore.media, "_registry", {"shouty": shouty})

    assert get_by_extension(".xyz") is shouty
    assert get_by_extension(".XyZ") is shouty
