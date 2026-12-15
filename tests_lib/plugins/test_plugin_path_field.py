"""``field_type="plugin_path"``: a path into a tree the plugin serves (#5834).

The plugin lists the tree one folder at a time through
:meth:`~vtscore.plugins.PluginBase.get_field_listing`, and
:func:`~vtscore.plugins.browse.normalize_path_listing` reads whatever it
returns into the one shape every listing route sends.  The field's value is
opaque to the framework: stripped and defaulted like text, never path-checked
against the server's filesystem.
"""

from __future__ import annotations

import argparse
from datetime import datetime

import pytest

import vtscore.security.path_validation as paths
from vtscore.datasets.importers.base.naming import derive_display_name
from vtscore.plugins import PathEntry, PathListing, PluginBase, PluginField
from vtscore.plugins.browse import clean_path, normalize_path_listing
from vtscore.plugins.normalize import normalize_field_values
from vtscore.plugins.schema import make_plugin_arg_schema


class _FakePlugin(PluginBase):
    """Bare-minimum stand-in for a real plugin instance."""

    name = "_fake_plugin_path"
    display_name = "Fake"
    description = "Fake plugin."

    def __init__(self, fields: list[PluginField]) -> None:
        self.fields = fields


def _path_field(**kwargs) -> PluginField:
    return PluginField(key="collection", label="Collection", field_type="plugin_path", **kwargs)


# ---------------------------------------------------------------------------
# The declaration
# ---------------------------------------------------------------------------


class TestDeclaration:
    def test_pick_defaults_to_file_and_is_serialised(self):
        assert _path_field().to_dict()["pick"] == "file"
        assert _path_field(pick="folder").to_dict()["pick"] == "folder"
        assert _path_field().to_dict()["field_type"] == "plugin_path"

    def test_the_hook_is_not_implemented_by_default(self):
        plugin = _FakePlugin([_path_field()])
        with pytest.raises(NotImplementedError, match="get_field_listing\\('collection'\\)"):
            plugin.get_field_listing("collection", "", {})


# ---------------------------------------------------------------------------
# normalize_path_listing
# ---------------------------------------------------------------------------


class TestNormalizePathListing:
    def test_a_path_listing_of_entries(self):
        listing = PathListing(
            directories=[PathEntry(name="Robins", path="birds/robins")],
            files=[PathEntry(name="tally.csv", path="birds/tally.csv", modified_at="2026-12-01 09:30", size_bytes=12)],
        )
        assert normalize_path_listing(listing, "birds") == {
            "directories": [{"name": "Robins", "path": "birds/robins", "modified_at": ""}],
            "files": [
                {"name": "tally.csv", "path": "birds/tally.csv", "modified_at": "2026-12-01 09:30", "size_bytes": 12}
            ],
            "current_path": "birds",
        }

    def test_bare_names_join_the_listed_folder(self):
        result = normalize_path_listing(PathListing(directories=["robins"], files=["tally.csv"]), "/birds/")
        assert [d["path"] for d in result["directories"]] == ["birds/robins"]
        assert [f["path"] for f in result["files"]] == ["birds/tally.csv"]
        assert result["files"][0]["size_bytes"] is None
        assert result["current_path"] == "birds"

    def test_at_the_root_a_name_is_its_own_path(self):
        result = normalize_path_listing({"directories": ["birds"]}, "")
        assert result == {
            "directories": [{"name": "birds", "path": "birds", "modified_at": ""}],
            "files": [],
            "current_path": "",
        }

    def test_mapping_entries_and_ids_for_paths(self):
        # An id-based API: the path is a chain of ids, the name what users read.
        listing = {
            "directories": [{"name": "Birds", "path": "c-17/"}],
            "files": [{"path": "c-17/f-3", "size_bytes": "40"}],
        }
        result = normalize_path_listing(listing, "")
        assert result["directories"] == [{"name": "Birds", "path": "c-17", "modified_at": ""}]
        # A file with no name is shown by its last path segment.
        assert result["files"] == [{"name": "f-3", "path": "c-17/f-3", "modified_at": "", "size_bytes": 40}]

    def test_a_datetime_is_formatted_to_sort_as_text(self):
        entry = PathEntry(name="a.wav", modified_at=datetime(2026, 3, 4, 5, 6, 7))
        result = normalize_path_listing(PathListing(files=[entry]), "")
        assert result["files"][0]["modified_at"] == "2026-03-04 05:06"

    def test_the_plugin_may_name_the_folder_it_listed(self):
        result = normalize_path_listing(PathListing(directories=["x"], current_path="/home/default/"), "")
        assert result["current_path"] == "home/default"
        assert result["directories"][0]["path"] == "home/default/x"

    @pytest.mark.parametrize(
        ("listing", "message"),
        [
            (["birds"], "must return a PathListing or a mapping"),
            ({"directories": "birds"}, "directories must be a list"),
            ({"files": {"name": "x"}}, "files must be a list"),
            ({"files": [42]}, "must be a PathEntry, a mapping or a name"),
            ({"files": [{"name": "  "}]}, "needs a name or a path"),
            ({"files": [{"name": "x", "size_bytes": "big"}]}, "size_bytes must be an integer"),
            ({"files": [{"name": "x", "size_bytes": True}]}, "size_bytes must be an integer"),
        ],
    )
    def test_a_malformed_listing_is_refused(self, listing, message):
        with pytest.raises(ValueError, match=message):
            normalize_path_listing(listing, "")

    @pytest.mark.parametrize(("raw", "clean"), [(None, ""), ("", ""), ("/", ""), (" /a/b/ ", "a/b"), ("a", "a")])
    def test_clean_path(self, raw, clean):
        assert clean_path(raw) == clean


# ---------------------------------------------------------------------------
# The value: normalised like text, never path-checked
# ---------------------------------------------------------------------------


class TestFieldValue:
    def test_the_value_is_stripped_but_not_confined_to_the_data_dir(self, tmp_path, monkeypatch):
        # Under multi-user confinement a server_path of this value would be
        # refused; a plugin_path names an entry in the plugin's own tree.
        monkeypatch.setattr(paths, "get_file_access_base_dir", lambda: tmp_path)
        values = {"collection": "  /projects/birds/2024  "}
        normalize_field_values(_FakePlugin([_path_field()]), values)
        assert values == {"collection": "/projects/birds/2024"}

    def test_a_blank_value_takes_the_default(self):
        values = {"collection": ""}
        normalize_field_values(_FakePlugin([_path_field(default="birds")]), values)
        assert values == {"collection": "birds"}

    def test_the_schema_loads_it_as_a_required_string(self):
        schema = make_plugin_arg_schema(_FakePlugin([_path_field()]))()
        assert schema.load({"collection": "birds/robins"}) == {"collection": "birds/robins"}
        with pytest.raises(Exception, match="may not be empty"):
            schema.load({"collection": "   "})

    def test_the_cli_takes_it_as_a_plain_string_flag(self):
        plugin = _FakePlugin([_path_field()])
        parser = argparse.ArgumentParser()
        plugin.add_cli_arguments(parser)
        values = vars(parser.parse_args(["--collection", " birds/robins "]))
        plugin.validate_cli_field_values(values)
        assert values == {"collection": "birds/robins"}

    def test_a_dataset_is_named_after_the_picked_entry(self):
        fields = [_path_field()]
        assert derive_display_name(fields, {"collection": "birds/robins/"}) == "robins"
