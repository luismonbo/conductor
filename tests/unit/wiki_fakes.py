"""In-memory stand-ins for Blob storage and the Azure CLI, shared by the scripts/wiki.py tests."""
from __future__ import annotations

from _wiki_sync import ConflictError


class FakeStore:
    """A container: name -> (bytes, ETag). Every write gets a new ETag; stale ETags conflict."""

    def __init__(self, blobs: dict[str, bytes] | None = None) -> None:
        self.blobs: dict[str, tuple[bytes, str]] = {}
        self.calls: list[tuple[str, ...]] = []
        self._version = 0
        for name, data in (blobs or {}).items():
            self.blobs[name] = (data, self._next_etag())

    def _next_etag(self) -> str:
        self._version += 1
        return f'"0x{self._version:04d}"'

    def writes(self) -> list[tuple[str, ...]]:
        return [call for call in self.calls if call[0] in {"upload_new", "replace", "delete"}]

    def list(self, prefix: str) -> list[tuple[str, str]]:
        self.calls.append(("list", prefix))
        return [(n, e) for n, (_, e) in sorted(self.blobs.items()) if n.startswith(prefix)]

    def download(self, name: str) -> bytes:
        self.calls.append(("download", name))
        return self.blobs[name][0]

    def upload_new(self, name: str, data: bytes) -> None:
        self.calls.append(("upload_new", name))
        if name in self.blobs:
            raise ConflictError(name)
        self.blobs[name] = (data, self._next_etag())

    def replace(self, name: str, data: bytes, etag: str) -> None:
        self.calls.append(("replace", name, etag))
        if name not in self.blobs or self.blobs[name][1] != etag:
            raise ConflictError(name)
        self.blobs[name] = (data, self._next_etag())

    def delete(self, name: str, etag: str) -> None:
        self.calls.append(("delete", name, etag))
        if name not in self.blobs or self.blobs[name][1] != etag:
            raise ConflictError(name)
        del self.blobs[name]
