"""What a ``"plugin_path"`` field's browser lists.

A :class:`~vtscore.plugins.PluginField` with ``field_type="plugin_path"``
renders as a path box whose *Browse* panel shows a tree the plugin serves (a
remote API's folders, a bucket's prefixes, a catalogue's collections).  The
plugin answers one question, through
:meth:`~vtscore.plugins.PluginBase.get_field_listing`: *what is inside this
folder?*  It answers with a :class:`PathListing`.

:class:`PathEntry` and :class:`PathListing` are the shapes a plugin builds;
:func:`normalize_path_listing` is the one reading of whatever it returned,
shared by every plugin family's listing route.  It is lenient on input (a
listing may be a :class:`PathListing` or a plain mapping, an entry a
:class:`PathEntry`, a mapping, or a bare name) and strict on output: one
JSON-ready dict whose every path is ``/``-separated, relative to the plugin's
root, and extends the folder it was listed under.

Paths are what the browser navigates by.  It builds its breadcrumbs and its
*Up* step by splitting a path on ``/``, so ``"a/b"`` is inside ``"a"``, which
is inside the root ``""``.  A plugin over an id-based API can still use ids:
a path of ``"<id>/<id>"`` navigates as well as one of names, and
:attr:`PathEntry.name` carries what the user reads.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class PathEntry:
    """One folder or file in a :class:`PathListing`.

    Attributes:
        name: What the browser shows on the row.
        path: The entry's path from the plugin's root, ``/``-separated.  Left
            empty, it is the listed folder's path joined with :attr:`name`,
            which is right whenever names are the path segments.  Picking
            the entry submits this string as the field's value.
        modified_at: Shown in the browser's *Modified* column, and sorted on
            as a string, so ``YYYY-MM-DD HH:MM`` sorts correctly.  A
            :class:`~datetime.datetime` is formatted that way for you.
        size_bytes: A file's size, for the *Size* column.  ``None`` (the
            default) leaves the cell blank; it is ignored on a folder.
    """

    name: str
    path: str = ""
    modified_at: str | datetime = ""
    size_bytes: int | None = None


#: One entry as :meth:`~vtscore.plugins.PluginBase.get_field_listing` may
#: return it: a :class:`PathEntry`, a mapping with the same keys, or a bare
#: name (whose path is the listed folder's path joined with it).
PathEntryLike = PathEntry | Mapping[str, Any] | str


@dataclass
class PathListing:
    """The contents of one folder of a plugin-served tree.

    Attributes:
        directories: The folders inside it.  The user opens one to list it.
        files: The files inside it.  The user picks one in a field whose
            :attr:`~vtscore.plugins.PluginField.pick` is ``"file"``.
        current_path: The folder these entries are in, when the plugin wants
            the browser to show a different one from the folder it asked
            for (a plugin that lists a default folder for the root, say).
            ``None`` means the folder asked for.
    """

    directories: list[PathEntryLike] = field(default_factory=list)
    files: list[PathEntryLike] = field(default_factory=list)
    current_path: str | None = None


def clean_path(path: Any) -> str:
    """*path* as the browser navigates by it: no surrounding ``/`` or blanks.

    ``None`` and ``""`` are both the root.
    """
    if path is None:
        return ""
    return str(path).strip().strip("/")


def _join(parent: str, name: str) -> str:
    return f"{parent}/{name}" if parent else name


def _modified_text(value: Any) -> str:
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    return "" if value is None else str(value)


def _size(value: Any) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"size_bytes must be an integer, not {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"size_bytes must be an integer, not {value!r}") from None


def _entry(raw: Any, parent: str, *, is_file: bool) -> dict[str, Any]:
    """One entry of a normalised listing, from any :data:`PathEntryLike`."""
    if isinstance(raw, PathEntry):
        name, path, modified, size = raw.name, raw.path, raw.modified_at, raw.size_bytes
    elif isinstance(raw, Mapping):
        name = raw.get("name")
        path = raw.get("path", "")
        modified = raw.get("modified_at", "")
        size = raw.get("size_bytes")
    elif isinstance(raw, str):
        name, path, modified, size = raw, "", "", None
    else:
        raise ValueError(f"A listing entry must be a PathEntry, a mapping or a name, not {type(raw).__name__}")

    name = "" if name is None else str(name).strip()
    path = clean_path(path)
    if not path:
        if not name:
            raise ValueError("A listing entry needs a name or a path")
        path = _join(parent, name.strip("/"))
    if not name:
        name = path.rsplit("/", 1)[-1]

    entry: dict[str, Any] = {"name": name, "path": path, "modified_at": _modified_text(modified)}
    if is_file:
        entry["size_bytes"] = _size(size)
    return entry


def _entries(raw: Any, parent: str, *, is_file: bool, label: str) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, Iterable):
        raise ValueError(f"A listing's {label} must be a list, not {type(raw).__name__}")
    return [_entry(item, parent, is_file=is_file) for item in raw]


def normalize_path_listing(listing: Any, path: str) -> dict[str, Any]:
    """Read what ``get_field_listing`` returned for *path* into its wire shape.

    *listing* is a :class:`PathListing` or a mapping with ``directories``,
    ``files`` and optionally ``current_path`` keys; each entry is a
    :class:`PathEntry`, a mapping with its keys, or a bare name.  The result
    is ``{"directories": [...], "files": [...], "current_path": str}``, every
    entry carrying ``name``, ``path`` and ``modified_at`` (files also
    ``size_bytes``, ``None`` when unknown), every path cleaned by
    :func:`clean_path`.

    Raises:
        ValueError: When *listing* is not one of those shapes, or an entry
            has neither a name nor a path.  The routes report this as a
            plugin bug (500), not as the user's mistake.
    """
    if isinstance(listing, PathListing):
        dirs, files, current = listing.directories, listing.files, listing.current_path
    elif isinstance(listing, Mapping):
        dirs = listing.get("directories")
        files = listing.get("files")
        current = listing.get("current_path")
    else:
        raise ValueError(f"get_field_listing must return a PathListing or a mapping, not {type(listing).__name__}")

    current_path = clean_path(path) if current is None else clean_path(current)
    return {
        "directories": _entries(dirs, current_path, is_file=False, label="directories"),
        "files": _entries(files, current_path, is_file=True, label="files"),
        "current_path": current_path,
    }


__all__ = ["PathEntry", "PathEntryLike", "PathListing", "clean_path", "normalize_path_listing"]
