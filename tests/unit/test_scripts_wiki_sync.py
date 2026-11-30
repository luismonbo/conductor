"""scripts/_wiki_sync.py: where the wiki lives in Blob, what differs, and conditional writes."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from azure.core import MatchConditions
from azure.core.exceptions import ResourceExistsError, ResourceModifiedError

import _wiki_sync as ws
from _common import ScriptError
from tests.unit.wiki_fakes import FakeStore

URL = "https://prodstwikiwesteu001.blob.core.windows.net"
TARGET = ws.BlobTarget(account_url=URL, container="wiki", prefix="")


def write_target(tmp_path: Path, **values: str) -> Path:
    lines = [f"{key}: {value!r}" for key, value in values.items()]
    (tmp_path / "site.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


def test_blob_target_reads_the_target_file(tmp_path):
    folder = write_target(tmp_path, wiki_blob_account_url=URL, wiki_blob_container="wiki")

    assert ws.blob_target("site", folder) == ws.BlobTarget(URL, "wiki", "")


@pytest.mark.parametrize("prefix,expected", [("wiki", "wiki/"), ("/wiki/", "wiki/"), ("", "")])
def test_prefix_is_a_folder(tmp_path, prefix, expected):
    folder = write_target(
        tmp_path, wiki_blob_account_url=URL, wiki_blob_container="wiki", wiki_blob_prefix=prefix
    )

    assert ws.blob_target("site", folder).prefix == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example.com",
        "http://abc.blob.core.windows.net",
        "https://abc.blob.core.windows.net.evil.com",
        "https://ABC.blob.core.windows.net",
        "https://abc.blob.core.windows.net/other",
    ],
)
def test_rejects_non_azure_storage_urls(tmp_path, url):
    folder = write_target(tmp_path, wiki_blob_account_url=url, wiki_blob_container="wiki")

    with pytest.raises(ScriptError, match="wiki_blob_account_url"):
        ws.blob_target("site", folder)


@pytest.mark.parametrize("container", ["Wiki", "a--b", "x", "-wiki"])
def test_rejects_invalid_container_names(tmp_path, container):
    folder = write_target(tmp_path, wiki_blob_account_url=URL, wiki_blob_container=container)

    with pytest.raises(ScriptError, match="wiki_blob_container"):
        ws.blob_target("site", folder)


def test_rejects_an_invalid_prefix(tmp_path):
    folder = write_target(
        tmp_path, wiki_blob_account_url=URL, wiki_blob_container="wiki", wiki_blob_prefix="../up"
    )

    with pytest.raises(ScriptError, match="wiki_blob_prefix"):
        ws.blob_target("site", folder)


def test_requires_the_blob_settings(tmp_path):
    folder = write_target(tmp_path, agent="website")

    with pytest.raises(ScriptError, match="wiki_blob_account_url"):
        ws.blob_target("site", folder)


@pytest.mark.parametrize("name", ["../x", "a/b", "Site", ""])
def test_rejects_traversal_in_target_name(tmp_path, name):
    with pytest.raises(ScriptError, match="target"):
        ws.blob_target(name, tmp_path)


def test_read_remote_strips_prefix_and_reports_strange_names():
    store = FakeStore({"wiki/a.md": b"A", "wiki/b/c.md": b"C", "wiki/Foo.md": b"F", "wiki/x.txt": b"X"})
    target = ws.BlobTarget(URL, "wiki", "wiki/")

    remote = ws.read_remote(store, target)

    assert sorted(remote.pages) == ["a.md", "b/c.md"]
    assert remote.pages["a.md"].data == b"A"
    assert remote.pages["a.md"].etag == store.blobs["wiki/a.md"][1]
    assert remote.strange == ["Foo.md", "x.txt"]
    assert remote.markdown_count == 3
    assert ("download", "wiki/Foo.md") not in store.calls


def test_make_plan_sorts_pages_into_buckets():
    remote = ws.read_remote(FakeStore({"same.md": b"1", "old.md": b"1", "gone.md": b"1", "Odd.md": b"1"}), TARGET)

    plan = ws.make_plan({"same.md": b"1", "old.md": b"2", "fresh.md": b"3"}, remote)

    assert plan == ws.Plan(
        new=["fresh.md"], changed=["old.md"], unchanged=["same.md"], remote_only=["gone.md"], strange=["Odd.md"]
    )


def apply(store: FakeStore, local: dict[str, bytes], delete: bool, target=TARGET) -> list[str]:
    remote = ws.read_remote(store, target)
    said: list[str] = []
    ws.apply_plan(store, target, ws.make_plan(local, remote), local, remote, delete, said.append)
    return said


def test_apply_uploads_new_without_overwrite_and_changed_with_etag():
    store = FakeStore({"old.md": b"1"})
    seen = store.blobs["old.md"][1]

    apply(store, {"old.md": b"2", "fresh.md": b"3"}, delete=False)

    assert store.writes() == [("upload_new", "fresh.md"), ("replace", "old.md", seen)]
    assert store.blobs["old.md"][0] == b"2"


def test_apply_writes_under_the_prefix():
    store = FakeStore({"wiki/old.md": b"1"})

    apply(store, {"old.md": b"2"}, delete=False, target=ws.BlobTarget(URL, "wiki", "wiki/"))

    assert store.blobs["wiki/old.md"][0] == b"2"


def test_apply_deletes_only_with_delete_flag():
    store = FakeStore({"gone.md": b"1"})

    apply(store, {}, delete=False)
    assert "gone.md" in store.blobs

    apply(store, {}, delete=True)
    assert "gone.md" not in store.blobs


def test_apply_uploads_before_deleting():
    store = FakeStore({"old-name.md": b"1", "index.md": b"links to old-name"})

    apply(store, {"new-name.md": b"1", "index.md": b"links to new-name"}, delete=True)

    kinds = [call[0] for call in store.writes()]
    assert kinds == ["upload_new", "replace", "delete"]


def test_apply_never_touches_strange_names():
    store = FakeStore({"Odd.md": b"1", "notes.txt": b"2"})

    apply(store, {"index.md": b"i"}, delete=True)

    assert {"Odd.md", "notes.txt"} <= set(store.blobs)
    assert all(call[1] not in {"Odd.md", "notes.txt"} for call in store.writes())


def test_conflict_stops_with_a_clear_error():
    store = FakeStore({"a.md": b"1", "b.md": b"1"})
    remote = ws.read_remote(store, TARGET)
    local = {"a.md": b"2", "b.md": b"2"}
    plan = ws.make_plan(local, remote)
    store.blobs["a.md"] = (b"someone else", '"0xffff"')

    with pytest.raises(ScriptError, match="a.md changed in Blob after the diff"):
        ws.apply_plan(store, TARGET, plan, local, remote, False, lambda _: None)

    assert ("replace", "b.md", remote.pages["b.md"].etag) not in store.calls


def test_apply_refuses_a_path_that_is_not_a_page():
    store = FakeStore()
    remote = ws.read_remote(store, TARGET)
    plan = ws.Plan(new=["../evil.md"], changed=[], unchanged=[], remote_only=[], strange=[])

    with pytest.raises(ScriptError, match="not a page path"):
        ws.apply_plan(store, TARGET, plan, {"../evil.md": b"x"}, remote, False, lambda _: None)

    assert store.writes() == []


def test_mirror_problems_finds_missing_and_different_pages():
    remote_after = ws.read_remote(FakeStore({"a.md": b"1", "b.md": b"old", "extra.md": b"x"}), TARGET)

    problems = ws.mirror_problems(remote_after, {"a.md": b"1", "b.md": b"new", "c.md": b"3"}, deleted=True)

    assert any("b.md" in p for p in problems)
    assert any("c.md" in p for p in problems)
    assert any("extra.md" in p for p in problems)
    assert not any(p.startswith("a.md") for p in problems)


def test_mirror_problems_keeps_extra_pages_without_delete():
    remote_after = ws.read_remote(FakeStore({"a.md": b"1", "extra.md": b"x"}), TARGET)

    assert ws.mirror_problems(remote_after, {"a.md": b"1"}, deleted=False) == []


def test_azure_adapter_uses_conditional_writes():
    client = MagicMock()
    client.list_blobs.return_value = [SimpleNamespace(name="wiki/a.md", etag='"e1"')]
    store = ws.AzureBlobStore(client)

    assert store.list("wiki/") == [("wiki/a.md", '"e1"')]
    client.list_blobs.assert_called_once_with(name_starts_with="wiki/")

    store.upload_new("wiki/b.md", b"B")
    assert client.upload_blob.call_args.kwargs["overwrite"] is False

    store.replace("wiki/a.md", b"A", '"e1"')
    kwargs = client.upload_blob.call_args.kwargs
    assert kwargs["overwrite"] is True
    assert kwargs["etag"] == '"e1"'
    assert kwargs["match_condition"] == MatchConditions.IfNotModified

    store.delete("wiki/a.md", '"e1"')
    kwargs = client.delete_blob.call_args.kwargs
    assert kwargs["etag"] == '"e1"'
    assert kwargs["match_condition"] == MatchConditions.IfNotModified


def test_azure_adapter_lists_the_whole_container_without_a_prefix():
    client = MagicMock()
    client.list_blobs.return_value = []

    ws.AzureBlobStore(client).list("")

    client.list_blobs.assert_called_once_with(name_starts_with=None)


@pytest.mark.parametrize("error", [ResourceExistsError("exists"), ResourceModifiedError("changed")])
def test_azure_adapter_turns_azure_conflicts_into_conflict_errors(error):
    client = MagicMock()
    client.upload_blob.side_effect = error
    client.delete_blob.side_effect = error
    store = ws.AzureBlobStore(client)

    with pytest.raises(ws.ConflictError):
        store.upload_new("a.md", b"x")
    with pytest.raises(ws.ConflictError):
        store.replace("a.md", b"x", '"e"')
    with pytest.raises(ws.ConflictError):
        store.delete("a.md", '"e"')


def test_live_problems_refuses_markdown_blobs_that_are_not_pages():
    remote = ws.read_remote(FakeStore({"Evil.md": b"x", "notes.txt": b"y"}), TARGET)
    plan = ws.make_plan({}, remote)

    problems = ws.live_problems(remote, plan, delete=True)

    assert len(problems) == 1
    assert "Evil.md" in problems[0] and "by hand" in problems[0]


def test_live_problems_checks_pages_that_stay_live():
    remote = ws.read_remote(FakeStore({"kept.md": b"\xff"}), TARGET)
    plan = ws.make_plan({}, remote)

    assert any("kept.md" in p and "not UTF-8" in p for p in ws.live_problems(remote, plan, delete=False))
    assert ws.live_problems(remote, plan, delete=True) == []
