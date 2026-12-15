"""The labelset-source field-options and field-listing routes (#5840).

A labelset source's form renders in the New Detector modal's auto-export
section and the Dashboard's Auto-export dialog.  Its ``dynamic_options``
selects and ``plugin_path`` fields are served the way every other family's
are, except that the values the deployment default fixes never reach the
browser, so the route lays them over the form's snapshot before calling the
source, and they win over anything the snapshot says for the same key.
The listing route's family-wide contract is covered beside the other
families' in ``tests/io/test_plugin_field_listing.py``.
"""

from __future__ import annotations

import pytest

from vtscore.labels.sources.base import LabelsetSource
from vtscore.plugins import PathListing, PluginField
from vtsearch import settings

OPTIONS_URL = "/api/labelset-sources/field-options/{name}"
LISTING_URL = "/api/labelset-sources/field-listing/{name}"


class _ProjectSource(LabelsetSource):
    """A source whose ``project`` list and ``folder`` tree depend on its account."""

    name = "_stub_projects"
    display_name = "Stub Projects"
    description = "Lists the projects and folders of one account."
    fields = [
        PluginField("server", "Server", "url"),
        PluginField("account", "Account", "text"),
        PluginField("project", "Project", "select", dynamic_options=True, depends_on=["account"]),
        PluginField("folder", "Folder", "plugin_path", pick="folder", depends_on=["project"]),
        PluginField("notes", "Notes", "text", required=False),
    ]

    def __init__(self, fail_with: Exception | None = None) -> None:
        super().__init__()
        self.calls: list[tuple[str, dict]] = []
        self._fail_with = fail_with

    def get_field_options(self, field_key, current_values):
        if field_key != "project":
            return super().get_field_options(field_key, current_values)
        self.calls.append((field_key, dict(current_values)))
        if self._fail_with is not None:
            raise self._fail_with
        account = current_values.get("account", "")
        return [(f"{account}-1", "Robins"), (f"{account}-2", "Wrens")]

    def get_field_listing(self, field_key, path, current_values):
        if field_key != "folder":
            return super().get_field_listing(field_key, path, current_values)
        self.calls.append((field_key, dict(current_values)))
        return PathListing(directories=[f"{current_values.get('project', '')}-inbox"], files=[])

    def _do_load(self, field_values):  # pragma: no cover - the routes never sync
        return []

    def _do_save(self, labelset, field_values):  # pragma: no cover - the routes never sync
        return None


@pytest.fixture
def source(monkeypatch) -> _ProjectSource:
    """A :class:`_ProjectSource` as the only labelset source the routes can find."""
    stub = _ProjectSource()
    monkeypatch.setattr("vtsearch.routes.settings.sources.list_labelset_sources", lambda: [stub])
    monkeypatch.setattr(
        "vtsearch.routes.settings.sources.get_labelset_source", lambda name: stub if name == stub.name else None
    )
    return stub


def _fix(source_name: str, **values: str) -> None:
    """Make *source_name* the deployment default, with *values* fixed."""
    settings.set_default_labelset_source({"source_name": source_name, "field_values": dict(values)})


class TestFieldOptions:
    def test_returns_the_sources_options(self, client, source):
        resp = client.post(
            OPTIONS_URL.format(name=source.name), json={"field_key": "project", "values": {"account": "t1"}}
        )

        assert resp.status_code == 200, resp.get_json()
        assert resp.get_json() == {
            "options": [{"value": "t1-1", "label": "Robins"}, {"value": "t1-2", "label": "Wrens"}]
        }
        assert source.calls == [("project", {"account": "t1"})]

    def test_unknown_source_is_404(self, client, source):
        resp = client.post(OPTIONS_URL.format(name="nope"), json={"field_key": "project"})

        assert resp.status_code == 404
        assert source.name in resp.get_json()["available"]

    def test_a_field_that_is_not_dynamic_is_400(self, client, source):
        resp = client.post(OPTIONS_URL.format(name=source.name), json={"field_key": "notes"})

        assert resp.status_code == 400
        assert "not dynamic" in resp.get_json()["message"]

    def test_a_source_error_is_502_with_its_message(self, client, monkeypatch):
        failing = _ProjectSource(fail_with=PermissionError("account locked"))
        monkeypatch.setattr("vtsearch.routes.settings.sources.list_labelset_sources", lambda: [failing])
        monkeypatch.setattr("vtsearch.routes.settings.sources.get_labelset_source", lambda name: failing)

        resp = client.post(OPTIONS_URL.format(name=failing.name), json={"field_key": "project"})

        assert resp.status_code == 502
        assert resp.get_json()["message"] == "account locked"


class TestFixedValues:
    """What the admin fixed reaches the source, though the form never holds it."""

    def test_fixed_values_fill_in_what_the_form_lacks(self, client, source):
        _fix(source.name, server="https://labels.example.org", account="admin")

        resp = client.post(OPTIONS_URL.format(name=source.name), json={"field_key": "project", "values": {}})

        assert resp.status_code == 200, resp.get_json()
        assert [o["value"] for o in resp.get_json()["options"]] == ["admin-1", "admin-2"]
        assert source.calls == [("project", {"server": "https://labels.example.org", "account": "admin"})]

    def test_a_fixed_value_wins_over_the_snapshots(self, client, source):
        # A client must not point a fixed field elsewhere, even for one lookup:
        # here, at a server of its own, with the admin's account riding along.
        _fix(source.name, server="https://labels.example.org", account="admin")

        resp = client.post(
            OPTIONS_URL.format(name=source.name),
            json={"field_key": "project", "values": {"server": "https://evil.example", "notes": "hi"}},
        )

        assert resp.status_code == 200, resp.get_json()
        assert source.calls == [
            ("project", {"server": "https://labels.example.org", "account": "admin", "notes": "hi"})
        ]

    def test_blank_values_in_the_default_fix_nothing(self, client, source):
        _fix(source.name, server="", account="admin")

        client.post(
            OPTIONS_URL.format(name=source.name),
            json={"field_key": "project", "values": {"server": "https://mine.example.org"}},
        )

        assert source.calls == [("project", {"server": "https://mine.example.org", "account": "admin"})]

    def test_a_default_naming_another_source_fixes_nothing_here(self, client, source):
        _fix("server_json_file", account="admin")

        client.post(OPTIONS_URL.format(name=source.name), json={"field_key": "project", "values": {"account": "mine"}})

        assert source.calls == [("project", {"account": "mine"})]

    def test_the_listing_route_lays_them_over_too(self, client, source):
        _fix(source.name, account="admin")

        resp = client.post(
            LISTING_URL.format(name=source.name),
            json={"field_key": "folder", "path": "", "values": {"project": "p7", "account": "mine"}},
        )

        assert resp.status_code == 200, resp.get_json()
        assert [d["name"] for d in resp.get_json()["directories"]] == ["p7-inbox"]
        assert source.calls == [("folder", {"project": "p7", "account": "admin"})]
