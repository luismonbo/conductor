"""Filesystem tools for the coding agent: read, list and edit files.

Every path the model sends goes through the Workspace (workspace.py): resolved
inside one root folder and refused outside it, the root being the agent's whole
filesystem, and refused where secrets may live (.git, .env files, what git
ignores). Error messages name only the path as the model sent it, never the
resolved one. edit_file is the only mutating tool, so it is the
only one with review(): the approval gate shows the owner a card before every
edit runs.

read_file and edit_file open only regular UTF-8 text files of at most
MAX_FILE_BYTES: a pipe would block the server, and a binary or huge file is
nothing to show a model or to edit by exact match. Each edit reads, changes
and writes its file without an await in between, so two runs never interleave
their edits of one file.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from harness.adapters.tools.workspace import Workspace
from harness.core.tools.base import ToolError, approval_review
from harness.core.types import ToolCall, ToolSpec

# One tool result must not eat the model's context window: a read returns at
# most this many characters and lines, a listing at most this many entries.
MAX_FILE_CHARS = 50_000
MAX_READ_LINES = 2_000
MAX_LIST_ENTRIES = 200
# The largest file read_file and edit_file open: source files are far smaller.
MAX_FILE_BYTES = 2 * 1024 * 1024


def _required_str(arguments: dict[str, Any], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"{key} is required")
    return value


def _whole_number(
    arguments: dict[str, Any], key: str, default: int, maximum: int | None = None
) -> int:
    # Missing or null means the default: small models send null for an optional
    # parameter.
    value = arguments.get(key)
    if value is None:
        return default
    try:
        number = max(1, int(value))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ToolError(f"{key} must be a whole number of 1 or more") from exc
    return number if maximum is None else min(number, maximum)


def _regular_file(path: Path, raw: str) -> Path:
    if path.is_dir():
        raise ToolError(f"{raw!r} is a directory; use list_files to look inside it")
    if not path.is_file():
        raise ToolError(f"{raw!r} is not a regular file")
    return path


def _existing_file(workspace: Workspace, raw: str) -> Path:
    path = workspace.path(raw)
    if not path.exists():
        raise ToolError(f"no file at {raw!r}")
    return _regular_file(path, raw)


def _load_text(path: Path, raw: str) -> str:
    """The file's text exactly as stored, newlines included."""
    try:
        with path.open("rb") as file:
            data = file.read(MAX_FILE_BYTES + 1)
    except OSError as exc:
        # strerror only: str(exc) would carry the absolute resolved path.
        raise ToolError(f"cannot read {raw!r}: {exc.strerror or 'unreadable'}") from exc
    if len(data) > MAX_FILE_BYTES:
        raise ToolError(
            f"{raw!r} is too large for these tools (over {MAX_FILE_BYTES // 2**20} MB)"
        )
    if b"\x00" in data:
        raise ToolError(f"{raw!r} is a binary file, not a UTF-8 text file")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f"{raw!r} is not a UTF-8 text file") from exc


def _lines(text: str) -> list[str]:
    """The text's lines, split on "\\n" only, each keeping its newline."""
    parts = text.split("\n")
    lines = [part + "\n" for part in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def _read_on(last: int, total: int) -> str:
    return f" Call read_file with offset={last + 1} to read on." if last < total else ""


def _page(text: str, offset: int, limit: int, raw: str) -> str:
    """Up to `limit` whole lines from line `offset`, within MAX_FILE_CHARS, with a
    note saying where to read on whenever that is not the whole file."""
    lines = _lines(text)
    total = len(lines)
    if not total:
        return "(empty file)"
    if offset > total:
        raise ToolError(f"offset {offset} is past the end of {raw!r}, which has {total} lines")
    start = offset - 1
    chosen: list[str] = []
    size = 0
    for line in lines[start : start + limit]:
        if size + len(line) > MAX_FILE_CHARS:
            break
        chosen.append(line)
        size += len(line)
    if not chosen:
        return (
            f"{lines[start][:MAX_FILE_CHARS]}\n\n[Line {offset} is longer than "
            f"{MAX_FILE_CHARS:,} characters and was cut.{_read_on(offset, total)}]"
        )
    last = start + len(chosen)
    body = "".join(chosen)
    if offset == 1 and last == total:
        return body
    return f"{body}\n\n[Lines {offset}-{last} of {total}.{_read_on(last, total)}]"


class ReadFileTool:
    """Returns lines of one workspace file, capped so they cannot flood the context."""

    def __init__(self, workspace: Workspace) -> None:
        self._workspace = workspace

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="read_file",
            description=(
                "Read a text file from the workspace. The path is relative to the "
                f"workspace root, e.g. 'src/main.py'. Returns up to {MAX_READ_LINES} "
                "lines from offset; when that is not the whole file, a note at the end "
                "says which lines you got and the offset to read on from."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The file's path, relative to the workspace root",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "The first line to return, counting from 1; defaults to 1",
                        "minimum": 1,
                    },
                    "limit": {
                        "type": "integer",
                        "description": (
                            f"How many lines to return; defaults to {MAX_READ_LINES}, "
                            "the most"
                        ),
                        "minimum": 1,
                        "maximum": MAX_READ_LINES,
                    },
                },
                "required": ["path"],
            },
            read_only=True,
        )

    async def run(self, arguments: dict[str, Any]) -> str:
        raw = _required_str(arguments, "path")
        offset = _whole_number(arguments, "offset", 1)
        limit = _whole_number(arguments, "limit", MAX_READ_LINES, maximum=MAX_READ_LINES)
        # The model sees "\n" newlines; edit_file writes them back as the file's own.
        text = _load_text(_existing_file(self._workspace, raw), raw).replace("\r\n", "\n")
        return _page(text, offset, limit, raw)


class ListFilesTool:
    """Lists one workspace directory's entries: folders first, then files."""

    def __init__(self, workspace: Workspace) -> None:
        self._workspace = workspace

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="list_files",
            description=(
                "List the files and folders of one workspace directory, one entry "
                "per line; folders end with '/'. Without a path, lists the workspace "
                "root. Off-limits entries (.git, .env files and paths git ignores) "
                "are left out, so a file missing from the list may still exist. Use "
                "read_file for a file's contents."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "The directory's path, relative to the workspace root; "
                            "defaults to the root"
                        ),
                    },
                },
            },
            read_only=True,
        )

    async def run(self, arguments: dict[str, Any]) -> str:
        raw = arguments.get("path") or "."
        if not isinstance(raw, str):
            raise ToolError("path must be a string")
        path = self._workspace.path(raw)
        if not path.exists():
            raise ToolError(f"no directory at {raw!r}")
        if not path.is_dir():
            raise ToolError(f"{raw!r} is not a directory")
        entries = sorted(
            self._workspace.visible(path.iterdir()),
            key=lambda p: (not p.is_dir(), p.name.lower()),
        )
        if not entries:
            return "(empty directory)"
        total = len(entries)
        lines = [f"{e.name}/" if e.is_dir() else e.name for e in entries]
        if total > MAX_LIST_ENTRIES:
            lines = lines[:MAX_LIST_ENTRIES]
            lines.append(f"[Truncated: {total - MAX_LIST_ENTRIES} more entries.]")
        return "\n".join(lines)


def _in_newline(text: str, newline: str) -> str:
    """`text` with every line break written as `newline`."""
    unified = text.replace("\r\n", "\n")
    return unified.replace("\n", newline) if newline != "\n" else unified


def _unique_match(text: str, old: str, raw: str) -> int:
    """Where `old` starts in `text`, when it starts at exactly one place.

    Searching again from one character past the first match finds any second
    one, overlapping or not, which counting matches with str.count would miss.
    """
    start = text.find(old)
    if start == -1:
        raise ToolError(
            f"old_string was not found in {raw!r}; read the file and copy "
            "the exact text to replace"
        )
    if text.find(old, start + 1) != -1:
        raise ToolError(
            f"old_string matches more than once in {raw!r}; include more "
            "surrounding text so it matches once"
        )
    return start


def _write(path: Path, raw: str, text: str) -> None:
    try:
        # newline="": the text already has the file's own line breaks.
        path.write_text(text, encoding="utf-8", newline="")
    except OSError as exc:
        raise ToolError(f"cannot write {raw!r}: {exc.strerror or 'unwritable'}") from exc


def _create(path: Path, raw: str, text: str) -> None:
    # The resolved path is inside the root, so are the folders above it.
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ToolError(f"cannot create {raw!r}: {exc.strerror or 'no folder'}") from exc
    try:
        # Exclusive creation prevents a concurrent file from being overwritten.
        with path.open("x", encoding="utf-8", newline="") as file:
            file.write(text)
    except FileExistsError as exc:
        raise ToolError(f"{raw!r} already exists; read it before editing") from exc
    except OSError as exc:
        raise ToolError(f"cannot create {raw!r}: {exc.strerror or 'unwritable'}") from exc


class EditFileTool:
    """Creates a workspace file or replaces one exact piece of text.

    HITL: review() is the card the approval gate shows before the edit runs,
    so the owner approves, denies or sends feedback on every change.
    """

    def __init__(self, workspace: Workspace) -> None:
        self._workspace = workspace

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="edit_file",
            description=(
                "Edit a workspace file. For a file with content, old_string must match "
                "its text exactly once: read the file first and copy the text to "
                "replace, with enough surrounding lines to be unique. An empty "
                "old_string creates a new file (and its folders) or fills an empty "
                "one, with new_string as the whole contents. An empty new_string "
                "deletes the matched text. Every change needs the owner's approval."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The file's path, relative to the workspace root",
                    },
                    "old_string": {
                        "type": "string",
                        "description": (
                            "The exact text to replace; it must occur once. Empty "
                            "for a new or empty file."
                        ),
                    },
                    "new_string": {
                        "type": "string",
                        "description": "The text that replaces old_string; empty deletes it",
                    },
                },
                "required": ["path", "old_string", "new_string"],
            },
        )

    def review(self, call: ToolCall) -> dict[str, Any]:
        """The card shown before the edit: the file, the text it replaces and the
        replacement, as the model gave them."""
        return approval_review(call)

    async def run(self, arguments: dict[str, Any]) -> str:
        raw = _required_str(arguments, "path")
        old = arguments.get("old_string")
        if not isinstance(old, str):
            raise ToolError("old_string is required; use an empty string to create a new file")
        new = arguments.get("new_string")
        if not isinstance(new, str):
            raise ToolError("new_string is required: an empty string deletes old_string")
        if old and old == new:
            raise ToolError("old_string and new_string are identical; there is nothing to change")
        path = self._workspace.path(raw)
        if not path.exists():
            if old:
                raise ToolError(
                    f"no file at {raw!r}; use an empty old_string to create a new file"
                )
            _create(path, raw, new)
            return f"Created {raw!r}."
        text = _load_text(_regular_file(path, raw), raw)
        if not old:
            if text:
                raise ToolError("old_string is required when editing a file that has content")
            _write(path, raw, new)
            return f"Wrote {raw!r}."
        # The model writes "\n"; its text takes the line break most of the file
        # uses, so a CRLF file stays CRLF and a stray "\r\n" doesn't flip an LF one.
        newline = "\r\n" if text.count("\r\n") * 2 > text.count("\n") else "\n"
        old, new = _in_newline(old, newline), _in_newline(new, newline)
        start = _unique_match(text, old, raw)
        _write(path, raw, text[:start] + new + text[start + len(old) :])
        return f"Edited {raw!r}."
