"""The wiki's Blob container: where it is, what differs from the local folder, and safe writes.

The target file gives the container; its URL must be an Azure Storage host, so the owner's token
never goes anywhere else. Blob contents are compared in memory and no remote name is ever used as
a file path. Writes are conditional on what the diff saw: a new page is created only if it still
doesn't exist, and a change or deletion applies only if the blob's ETag hasn't moved since.
Names that aren't page paths are reported and never touched.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from azure.core import MatchConditions
from azure.core.exceptions import ResourceExistsError, ResourceModifiedError, ResourceNotFoundError
from azure.identity import AzureCliCredential
from azure.storage.blob import ContainerClient, ContentSettings

from _common import ScriptError, first_line, visible
from _wiki_local import PAGE_PATH, content_problems, one_line
from harness.config.targets import DEFAULT_TARGETS_DIR, resolve_target_overrides

_TARGET_NAME = re.compile(r"^[a-z0-9-]+$")
_ACCOUNT_URL = re.compile(r"^https://[a-z0-9]{3,24}\.blob\.core\.windows\.net/?$")
_CONTAINER = re.compile(r"^[a-z0-9](?!.*--)[a-z0-9-]{1,61}[a-z0-9]$")
_SEGMENT = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_MARKDOWN = ContentSettings(content_type="text/markdown; charset=utf-8")
_CONFLICTS = (ResourceExistsError, ResourceModifiedError, ResourceNotFoundError)


class ConflictError(Exception):
    """The blob changed (or appeared, or went away) after the diff read it."""


@dataclass(frozen=True)
class BlobTarget:
    account_url: str
    container: str
    prefix: str  # "" or "folder/"


@dataclass(frozen=True)
class RemotePage:
    data: bytes
    etag: str


@dataclass(frozen=True)
class Remote:
    pages: dict[str, RemotePage]  # page path without the prefix -> content and ETag
    strange: list[str]  # names under the prefix that aren't page paths; never touched
    markdown_count: int  # every .md blob under the prefix: what the app will load


@dataclass(frozen=True)
class Plan:
    new: list[str]
    changed: list[str]
    unchanged: list[str]
    remote_only: list[str]
    strange: list[str]


class BlobStore(Protocol):
    def list(self, prefix: str) -> list[tuple[str, str]]: ...
    def download(self, name: str) -> bytes: ...
    def upload_new(self, name: str, data: bytes) -> None: ...
    def replace(self, name: str, data: bytes, etag: str) -> None: ...
    def delete(self, name: str, etag: str) -> None: ...


def blob_target(target: str, targets_dir: Path = DEFAULT_TARGETS_DIR) -> BlobTarget:
    """The container named in config/targets/<target>.yaml, validated."""
    if not _TARGET_NAME.match(target):
        raise ScriptError(f"target {visible(target)!r} isn't a target name (lowercase, digits, -)")
    try:
        raw = resolve_target_overrides(target, targets_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise ScriptError(first_line(exc)) from exc
    source = f"{targets_dir}/{target}.yaml"
    url = str(raw.get("wiki_blob_account_url") or "")
    container = str(raw.get("wiki_blob_container") or "")
    folder = str(raw.get("wiki_blob_prefix") or "").strip("/")
    if not _ACCOUNT_URL.match(url):
        raise ScriptError(
            f"{source}: wiki_blob_account_url must be https://<account>.blob.core.windows.net "
            f"(got {visible(url)!r})"
        )
    if not _CONTAINER.match(container):
        raise ScriptError(f"{source}: wiki_blob_container isn't a container name ({visible(container)!r})")
    if folder and not all(_SEGMENT.match(segment) for segment in folder.split("/")):
        raise ScriptError(f"{source}: wiki_blob_prefix isn't a folder name ({visible(folder)!r})")
    return BlobTarget(account_url=url, container=container, prefix=f"{folder}/" if folder else "")


class AzureBlobStore:
    """BlobStore over an azure-storage-blob ContainerClient."""

    def __init__(self, client: Any) -> None:
        self._client = client

    def list(self, prefix: str) -> list[tuple[str, str]]:
        blobs = self._client.list_blobs(name_starts_with=prefix or None)
        return [(blob.name, blob.etag) for blob in blobs]

    def download(self, name: str) -> bytes:
        return self._client.download_blob(name).readall()

    def upload_new(self, name: str, data: bytes) -> None:
        try:
            self._client.upload_blob(name, data, overwrite=False, content_settings=_MARKDOWN)
        except _CONFLICTS as exc:
            raise ConflictError(name) from exc

    def replace(self, name: str, data: bytes, etag: str) -> None:
        try:
            self._client.upload_blob(
                name,
                data,
                overwrite=True,
                etag=etag,
                match_condition=MatchConditions.IfNotModified,
                content_settings=_MARKDOWN,
            )
        except _CONFLICTS as exc:
            raise ConflictError(name) from exc

    def delete(self, name: str, etag: str) -> None:
        try:
            self._client.delete_blob(name, etag=etag, match_condition=MatchConditions.IfNotModified)
        except _CONFLICTS as exc:
            raise ConflictError(name) from exc


@contextmanager
def open_blob_store(target: BlobTarget) -> Iterator[AzureBlobStore]:
    """The container, signed in as the owner's `az login` (the same identity as the az calls)."""
    with (
        AzureCliCredential() as credential,
        ContainerClient(target.account_url, target.container, credential=credential) as client,
    ):
        yield AzureBlobStore(client)


def read_remote(store: BlobStore, target: BlobTarget) -> Remote:
    """Every page under the prefix, downloaded to memory, plus the names left alone."""
    pages: dict[str, RemotePage] = {}
    strange: list[str] = []
    markdown = 0
    for name, etag in store.list(target.prefix):
        if not name.startswith(target.prefix):
            continue
        path = name[len(target.prefix):]
        if path.endswith(".md"):
            markdown += 1
        if PAGE_PATH.match(path):
            pages[path] = RemotePage(data=store.download(name), etag=etag)
        else:
            strange.append(path)
    return Remote(pages=pages, strange=sorted(strange), markdown_count=markdown)


def make_plan(local: dict[str, bytes], remote: Remote) -> Plan:
    shared = local.keys() & remote.pages.keys()
    return Plan(
        new=sorted(local.keys() - remote.pages.keys()),
        changed=sorted(p for p in shared if local[p] != remote.pages[p].data),
        unchanged=sorted(p for p in shared if local[p] == remote.pages[p].data),
        remote_only=sorted(remote.pages.keys() - local.keys()),
        strange=list(remote.strange),
    )


def apply_plan(
    store: BlobStore,
    target: BlobTarget,
    plan: Plan,
    local: dict[str, bytes],
    remote: Remote,
    delete: bool,
    say: Callable[[str], None],
) -> None:
    """Uploads first, then deletions (only with `delete`), each conditional on the diff."""
    deletions = plan.remote_only if delete else []
    for path in [*plan.new, *plan.changed, *deletions]:
        if not PAGE_PATH.match(path):
            raise ScriptError(f"{visible(path)}: not a page path; nothing written")
    steps: list[tuple[str, Callable[[], None]]] = []
    for path in plan.new:
        steps.append((f"uploaded {path} (new)", _bind(store.upload_new, target.prefix + path, local[path])))
    for path in plan.changed:
        steps.append(
            (f"uploaded {path}", _bind(store.replace, target.prefix + path, local[path], remote.pages[path].etag))
        )
    for path in deletions:
        steps.append((f"deleted {path}", _bind(store.delete, target.prefix + path, remote.pages[path].etag)))
    for message, step in steps:
        try:
            step()
        except ConflictError as exc:
            path = str(exc).removeprefix(target.prefix)
            raise ScriptError(f"{path} changed in Blob after the diff; run diff again") from exc
        say(message)


def _bind(function: Callable[..., None], *args: Any) -> Callable[[], None]:
    return lambda: function(*args)


def live_problems(remote: Remote, plan: Plan, delete: bool) -> list[str]:
    """What the app would load after this push that nobody reviewed or that would break it.

    The app loads every .md blob under the prefix, so one that isn't a page path blocks the push
    until someone removes it by hand. Pages kept only in Blob stay live, so they must pass the
    same content checks as local pages.
    """
    problems = [
        f"{name}: in Blob, the app loads it as a page, but it isn't a page path; "
        "delete it from the container by hand"
        for name in remote.strange
        if name.endswith(".md")
    ]
    if not delete:
        for path in plan.remote_only:
            problems += [
                f"{problem} (only in Blob; it stays live unless you pass --delete)"
                for problem in content_problems(path, remote.pages[path].data)
            ]
    return [one_line(problem) for problem in problems]


def mirror_problems(remote_after: Remote, local: dict[str, bytes], deleted: bool) -> list[str]:
    """What still differs between Blob and the local folder after a push."""
    problems: list[str] = []
    for path, data in sorted(local.items()):
        page = remote_after.pages.get(path)
        if page is None:
            problems.append(f"{path}: missing from Blob after the upload")
        elif page.data != data:
            problems.append(f"{path}: differs in Blob after the upload")
    if deleted:
        for path in sorted(remote_after.pages.keys() - local.keys()):
            problems.append(f"{path}: still in Blob after --delete")
    return problems
