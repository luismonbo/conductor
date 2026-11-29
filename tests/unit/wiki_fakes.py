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


class FakeAz:
    """`az containerapp <noun> <verb> ...`: scripted outputs per (noun, verb), the last one repeating."""

    def __init__(self, responses: dict[tuple[str, str], str | list[str]]) -> None:
        self.responses = {key: [value] if isinstance(value, str) else list(value) for key, value in responses.items()}
        self.calls: list[tuple[list[str], float]] = []

    def __call__(self, args: list[str], timeout: float) -> str:
        self.calls.append((list(args), timeout))
        queue = self.responses[(args[1], args[2])]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def called(self, noun: str, verb: str) -> list[list[str]]:
        return [args for args, _ in self.calls if args[1:3] == [noun, verb]]
