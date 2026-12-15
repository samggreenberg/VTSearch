"""The listing routes behind ``plugin_path`` fields (#5834).

A ``plugin_path`` field's browser lists a tree the plugin serves, one folder
at a time, through the plugin's ``get_field_listing``.  Every plugin family
that has a dynamic-options route has a listing route beside it, all backed by
:func:`vtsearch.routes._plugins.plugin_field_listing`; the success path and
the lookup errors are checked for each family, and the shared helper's error
mapping on one.
"""

from __future__ import annotations

from typing import Any

import pytest

from vtscore.plugins import PathEntry, PathListing, PluginBase, PluginField

#: (route module, getter name, lister name, URL template) per plugin family.
FAMILIES = [
    pytest.param(
        "vtsearch.routes.datasets.staging",
        "get_importer",
        "list_importers",
        "/api/dataset/import/{name}/listing",
        id="dataset-importer",
    ),
    pytest.param(
        "vtsearch.routes.media.datasource",
        "get_datasource_importer",
        "list_datasource_importers",
        "/api/datasource-import/{name}/listing",
        id="datasource-importer",
    ),
    pytest.param(
        "vtsearch.routes.media.seed",
        "get_seed_importer",
        "list_seed_importers",
        "/api/seed-import/{name}/listing",
        id="seed-importer",
    ),
    pytest.param(
        "vtsearch.routes.labels.importers",
        "get_label_importer",
        "list_label_importers",
        "/api/label-importers/field-listing/{name}",
        id="label-importer",
    ),
    pytest.param(
        "vtsearch.routes.labels.exporters",
        "get_exporter",
        "list_exporters",
        "/api/exporters/field-listing/{name}",
        id="exporter",
    ),
    pytest.param(
        "vtsearch.routes.settings.io",
        "get_settings_importer",
        "list_settings_importers",
        "/api/settings-importers/field-listing/{name}",
        id="settings-importer",
    ),
    pytest.param(
        "vtsearch.routes.settings.io",
        "get_settings_exporter",
        "list_settings_exporters",
        "/api/settings-exporters/field-listing/{name}",
        id="settings-exporter",
    ),
    pytest.param(
        "vtsearch.routes.settings.sources",
        "get_labelset_source",
        "list_labelset_sources",
        "/api/labelset-sources/field-listing/{name}",
        id="labelset-source",
    ),
]

#: The tree the stub serves: an API's collections, as an id-free name tree.
TREE: dict[str, PathListing] = {
    "": PathListing(directories=["birds", PathEntry(name="Cars", path="cars")], files=["readme.txt"]),
    "birds": PathListing(
        directories=[],
        files=[PathEntry(name="Robins", path="birds/robins", modified_at="2026-12-01 09:30", size_bytes=2048)],
    ),
}


class _TreePlugin(PluginBase):
    """A plugin whose ``collection`` field browses :data:`TREE`."""

    name = "_stub_tree"
    display_name = "Stub Tree"
    description = "Serves a small folder tree to a plugin_path field."
    fields = [
        PluginField("token", "API token", "text", required=False),
        PluginField("collection", "Collection", "plugin_path", pick="folder", depends_on=["token"]),
    ]

    def __init__(self, result: Any = None, fail_with: Exception | None = None) -> None:
        super().__init__()
        self.calls: list[tuple[str, str, dict]] = []
        self._result = result
        self._fail_with = fail_with

    def get_field_listing(self, field_key, path, current_values):
        if field_key != "collection":
            return super().get_field_listing(field_key, path, current_values)
        self.calls.append((field_key, path, dict(current_values)))
        if self._fail_with is not None:
            raise self._fail_with
        if self._result is not None:
            return self._result
        if path not in TREE:
            raise LookupError(f"No collection {path!r}")
        return TREE[path]


class _NoListingPlugin(PluginBase):
    """Declares a ``plugin_path`` field but never implemented the hook."""

    name = "_stub_no_listing"
    display_name = "Stub No Listing"
    description = "A plugin_path field with no get_field_listing."
    fields = [PluginField("collection", "Collection", "plugin_path")]


def _register(monkeypatch, module: str, getter: str, lister: str, plugin: PluginBase) -> None:
    """Make *plugin* the only plugin the family's routes can find."""
    monkeypatch.setattr(f"{module}.{lister}", lambda: [plugin])
    monkeypatch.setattr(f"{module}.{getter}", lambda name: plugin if name == plugin.name else None)


@pytest.mark.parametrize(("module", "getter", "lister", "url"), FAMILIES)
class TestListingRouteEveryFamily:
    def test_lists_one_folder_through_the_plugin(self, client, monkeypatch, module, getter, lister, url):
        plugin = _TreePlugin()
        _register(monkeypatch, module, getter, lister, plugin)

        resp = client.post(
            url.format(name=plugin.name),
            json={"field_key": "collection", "path": "/birds/", "values": {"token": "secret"}},
        )

        assert resp.status_code == 200, resp.get_json()
        assert resp.get_json() == {
            "directories": [],
            "files": [
                {"name": "Robins", "path": "birds/robins", "modified_at": "2026-12-01 09:30", "size_bytes": 2048}
            ],
            "current_path": "birds",
        }
        # The plugin sees the cleaned path and the form's values.
        assert plugin.calls == [("collection", "birds", {"token": "secret"})]

    def test_root_listing_fills_in_paths_from_names(self, client, monkeypatch, module, getter, lister, url):
        plugin = _TreePlugin()
        _register(monkeypatch, module, getter, lister, plugin)

        resp = client.post(url.format(name=plugin.name), json={"field_key": "collection"})

        assert resp.status_code == 200, resp.get_json()
        body = resp.get_json()
        assert body["current_path"] == ""
        assert body["directories"] == [
            {"name": "birds", "path": "birds", "modified_at": ""},
            {"name": "Cars", "path": "cars", "modified_at": ""},
        ]
        assert body["files"] == [{"name": "readme.txt", "path": "readme.txt", "modified_at": "", "size_bytes": None}]

    def test_unknown_plugin_is_404(self, client, monkeypatch, module, getter, lister, url):
        _register(monkeypatch, module, getter, lister, _TreePlugin())

        resp = client.post(url.format(name="nope"), json={"field_key": "collection"})

        assert resp.status_code == 404

    def test_plugin_error_is_502_with_its_message(self, client, monkeypatch, module, getter, lister, url):
        plugin = _TreePlugin()
        _register(monkeypatch, module, getter, lister, plugin)

        resp = client.post(url.format(name=plugin.name), json={"field_key": "collection", "path": "boats"})

        assert resp.status_code == 502
        assert "No collection 'boats'" in resp.get_json()["message"]


class TestListingRouteErrors:
    """The shared helper's checks, exercised through the dataset-importer route."""

    URL = "/api/dataset/import/{name}/listing"

    def _post(self, client, monkeypatch, plugin, body):
        _register(monkeypatch, "vtsearch.routes.datasets.staging", "get_importer", "list_importers", plugin)
        return client.post(self.URL.format(name=plugin.name), json=body)

    def test_a_field_that_is_not_plugin_path_is_400(self, client, monkeypatch):
        resp = self._post(client, monkeypatch, _TreePlugin(), {"field_key": "token"})
        assert resp.status_code == 400
        assert "not a plugin_path field" in resp.get_json()["message"]

    def test_an_unknown_field_is_400(self, client, monkeypatch):
        resp = self._post(client, monkeypatch, _TreePlugin(), {"field_key": "nope"})
        assert resp.status_code == 400

    def test_a_missing_field_key_is_422(self, client, monkeypatch):
        resp = self._post(client, monkeypatch, _TreePlugin(), {"path": ""})
        assert resp.status_code == 422

    def test_an_unimplemented_hook_is_501(self, client, monkeypatch):
        resp = self._post(client, monkeypatch, _NoListingPlugin(), {"field_key": "collection"})
        assert resp.status_code == 501
        assert "get_field_listing" in resp.get_json()["message"]

    def test_a_listing_of_the_wrong_shape_is_500(self, client, monkeypatch):
        resp = self._post(client, monkeypatch, _TreePlugin(result=["birds"]), {"field_key": "collection"})
        assert resp.status_code == 500
        assert "bad listing" in resp.get_json()["message"]

    def test_a_mapping_listing_with_a_current_path_is_honoured(self, client, monkeypatch):
        listing = {"directories": [{"name": "2024"}], "current_path": "birds/archive"}
        resp = self._post(client, monkeypatch, _TreePlugin(result=listing), {"field_key": "collection"})
        assert resp.status_code == 200
        assert resp.get_json() == {
            "directories": [{"name": "2024", "path": "birds/archive/2024", "modified_at": ""}],
            "files": [],
            "current_path": "birds/archive",
        }


class TestFieldSchemaListing:
    def test_importer_listing_carries_plugin_path_and_pick(self, client, monkeypatch):
        plugin = _TreePlugin()
        _register(monkeypatch, "vtsearch.routes.labels.exporters", "get_exporter", "list_exporters", plugin)
        monkeypatch.setattr("vtsearch.settings.filter_visible_plugins", lambda kind, plugins: list(plugins))

        resp = client.get("/api/exporters")

        assert resp.status_code == 200
        (entry,) = resp.get_json()
        field = next(f for f in entry["fields"] if f["key"] == "collection")
        assert field["field_type"] == "plugin_path"
        assert field["pick"] == "folder"
        assert field["depends_on"] == ["token"]


class TestOriginReloadLeavesPluginPathsAlone:
    """A reload re-checks slash-bearing origin values as server paths; a
    ``plugin_path`` value names no server file, so it is not checked."""

    def test_plugin_path_value_is_neither_checked_nor_rewritten(self, tmp_path, monkeypatch):
        import vtscore.security.path_validation as paths
        from vtsearch.routes.datasets.load import _confine_origin_field_paths

        monkeypatch.setattr(paths, "get_file_access_base_dir", lambda: tmp_path)
        values = {"collection": "/projects/birds/2024"}

        _confine_origin_field_paths(_TreePlugin(), values)

        assert values == {"collection": "/projects/birds/2024"}

    def test_a_text_field_with_the_same_value_is_still_refused(self, tmp_path, monkeypatch):
        from werkzeug.exceptions import HTTPException

        import vtscore.security.path_validation as paths
        from vtsearch.routes.datasets.load import _confine_origin_field_paths

        monkeypatch.setattr(paths, "get_file_access_base_dir", lambda: tmp_path)
        values = {"token": "/projects/birds/2024"}

        with pytest.raises(HTTPException) as exc:
            _confine_origin_field_paths(_TreePlugin(), values)
        assert exc.value.code == 400
