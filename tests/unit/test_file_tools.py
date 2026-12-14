"""The coding agent's file tools: sandboxed to their root, kept away from what
may hold secrets, safe on any file they meet, and every failure explained to the
model in a way it can act on."""
from __future__ import annotations

import os
import re
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness.adapters.tools.files import (
    MAX_FILE_BYTES,
    MAX_FILE_CHARS,
    MAX_LIST_ENTRIES,
    MAX_READ_LINES,
    EditFileTool,
    ListFilesTool,
    ReadFileTool,
)
from harness.adapters.tools.workspace import Workspace
from harness.agents.coding.tools import build_tools
from harness.core.tools.base import ApprovalTool
from harness.core.tools.registry import ToolRegistry
from harness.core.types import ToolCall


def _git(folder: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=folder, check=True, capture_output=True)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A git workspace with a file, a directory and a sibling outside it."""
    ws = tmp_path / "ws"
    ws.mkdir()
    _git(ws, "init", "-q")
    (ws / "src").mkdir()
    (ws / "src" / "main.py").write_text("def main():\n    return 1\n", encoding="utf-8")
    (ws / "notes.txt").write_text("hello\nworld\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("secret outside", encoding="utf-8")
    return ws


@pytest.fixture
def links(root: Path) -> Path:
    """The workspace plus links inside it that point out: to a file and to a folder."""
    outside_dir = root.parent / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "x.txt").write_text("secret outside", encoding="utf-8")
    (root / "link.txt").symlink_to(root.parent / "outside.txt")
    (root / "linkdir").symlink_to(outside_dir)
    return root


@pytest.fixture
def secrets(root: Path) -> Path:
    """The workspace plus the kinds of file the agent must not open, and a
    gitignored docs/ folder that the owner may choose to open."""
    (root / ".env").write_text("API_KEY=sk-live-1\n", encoding="utf-8")  # not gitignored
    (root / ".envrc").write_text("export TOKEN=sk-live-2\n", encoding="utf-8")
    (root / "config").mkdir()
    (root / "config" / ".env.local").write_text("DB_PASSWORD=sk-live-3\n", encoding="utf-8")
    (root / ".env.example").write_text("API_KEY=\n", encoding="utf-8")
    (root / ".gitignore").write_text("secret.txt\nlogs/\ndocs/\n", encoding="utf-8")
    (root / "secret.txt").write_text("sk-live-4\n", encoding="utf-8")
    (root / "logs").mkdir()
    (root / "logs" / "app.log").write_text("sk-live-5\n", encoding="utf-8")
    (root / "docs").mkdir()
    (root / "docs" / "plan.md").write_text("# Plan\n", encoding="utf-8")
    return root


def _registry(root: Path, allowed: tuple[str, ...] = ()) -> ToolRegistry:
    workspace = Workspace(root, allowed)
    registry = ToolRegistry()
    registry.register(ReadFileTool(workspace))
    registry.register(ListFilesTool(workspace))
    registry.register(EditFileTool(workspace))
    return registry


async def _call(registry: ToolRegistry, name: str, arguments: dict):
    return await registry.dispatch(ToolCall(id="c1", name=name, arguments=arguments))


def _deps(coding_dir: str, allow_ignored: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        settings=SimpleNamespace(coding_dir=coding_dir, coding_allow_ignored=allow_ignored)
    )


def _text(content: str) -> str:
    """A read's file text, without the note read_file appends to a partial read."""
    return re.sub(r"\n\n\[[^\]]*\]\Z", "", content)


def _next_offset(content: str) -> int:
    """The offset a partial read's note says to read on from."""
    match = re.search(r"offset=(\d+)", content)
    assert match, content
    return int(match.group(1))


# Both tools that open a file, with the arguments edit_file needs besides the path.
_OPENING_TOOLS = pytest.mark.parametrize(
    "name, extra",
    [("read_file", {}), ("edit_file", {"old_string": "a", "new_string": "b"})],
    ids=["read_file", "edit_file"],
)


# --- read_file ---------------------------------------------------------------


async def test_read_file_returns_the_contents(root):
    result = await _call(_registry(root), "read_file", {"path": "src/main.py"})

    assert not result.is_error
    assert result.content == "def main():\n    return 1\n"


@pytest.mark.parametrize("arguments", [{}, {"path": ""}, {"path": None}, {"path": 7}], ids=repr)
async def test_read_file_without_a_path_is_explained(root, arguments):
    result = await _call(_registry(root), "read_file", arguments)

    assert result.is_error
    assert "path is required" in result.content


async def test_read_file_of_a_missing_file_is_explained(root):
    result = await _call(_registry(root), "read_file", {"path": "nope.py"})

    assert result.is_error
    assert "nope.py" in result.content


async def test_read_file_of_a_directory_points_at_list_files(root):
    result = await _call(_registry(root), "read_file", {"path": "src"})

    assert result.is_error
    assert "directory" in result.content


async def test_read_file_of_an_empty_file_says_so(root):
    (root / "empty.txt").write_text("", encoding="utf-8")

    result = await _call(_registry(root), "read_file", {"path": "empty.txt"})

    assert not result.is_error
    assert result.content == "(empty file)"


async def test_read_file_returns_the_lines_asked_for(root):
    (root / "ten.txt").write_text("".join(f"{n}\n" for n in range(1, 11)), encoding="utf-8")

    result = await _call(
        _registry(root), "read_file", {"path": "ten.txt", "offset": 3, "limit": 2}
    )

    assert not result.is_error
    assert _text(result.content) == "3\n4\n"
    assert _next_offset(result.content) == 5


async def test_read_file_returns_at_most_the_line_limit_by_default(root):
    numbers = "".join(f"{n}\n" for n in range(1, MAX_READ_LINES + 11))
    (root / "many.txt").write_text(numbers, encoding="utf-8")

    result = await _call(_registry(root), "read_file", {"path": "many.txt"})

    assert _text(result.content).splitlines()[-1] == str(MAX_READ_LINES)
    assert _next_offset(result.content) == MAX_READ_LINES + 1


async def test_read_file_cut_at_the_size_cap_says_where_to_read_on(root):
    # 1,000 numbered lines of 100 characters: twice the cap, within the line limit.
    lines = [f"{n:05d}{'x' * 94}\n" for n in range(1, 1001)]
    (root / "wide.txt").write_text("".join(lines), encoding="utf-8")
    registry = _registry(root)

    first = await _call(registry, "read_file", {"path": "wide.txt"})
    offset = _next_offset(first.content)
    second = await _call(registry, "read_file", {"path": "wide.txt", "offset": offset})

    assert len(_text(first.content)) <= MAX_FILE_CHARS
    assert _text(first.content) == "".join(lines[: offset - 1])  # whole lines, none skipped
    assert _text(second.content).startswith(lines[offset - 1])


async def test_read_file_cuts_a_line_longer_than_the_cap(root):
    (root / "minified.js").write_text("x" * (MAX_FILE_CHARS + 500), encoding="utf-8")

    result = await _call(_registry(root), "read_file", {"path": "minified.js"})

    assert not result.is_error
    assert _text(result.content) == "x" * MAX_FILE_CHARS


async def test_read_file_offset_past_the_end_is_explained(root):
    result = await _call(_registry(root), "read_file", {"path": "notes.txt", "offset": 9})

    assert result.is_error
    assert "past the end" in result.content


@pytest.mark.parametrize(
    "path",
    ["../outside.txt", "/etc/hosts"],
    ids=["relative-escape", "absolute-outside"],
)
async def test_read_file_refuses_paths_outside_the_root(root, path):
    result = await _call(_registry(root), "read_file", {"path": path})

    assert result.is_error
    assert "outside the workspace" in result.content
    assert "secret outside" not in result.content


# --- what read_file and edit_file refuse to open -----------------------------


@_OPENING_TOOLS
async def test_file_tools_refuse_a_binary_file(root, name, extra):
    (root / "blob.bin").write_bytes(b"a\x00\x01\x02ELF\x00")  # valid UTF-8, but NUL bytes

    result = await _call(_registry(root), name, {"path": "blob.bin", **extra})

    assert result.is_error
    assert "binary" in result.content


@_OPENING_TOOLS
async def test_file_tools_refuse_a_file_that_is_not_utf8(root, name, extra):
    (root / "latin1.txt").write_bytes("café".encode("latin-1"))

    result = await _call(_registry(root), name, {"path": "latin1.txt", **extra})

    assert result.is_error
    assert "UTF-8" in result.content


@_OPENING_TOOLS
async def test_file_tools_refuse_a_file_over_the_size_limit(root, name, extra):
    (root / "huge.txt").write_bytes(b"a" * (MAX_FILE_BYTES + 1))

    result = await _call(_registry(root), name, {"path": "huge.txt", **extra})

    assert result.is_error
    assert "too large" in result.content


@_OPENING_TOOLS
async def test_file_tools_refuse_a_pipe_without_blocking(root, name, extra):
    fifo = root / "pipe"
    os.mkfifo(fifo)
    # A safety valve, not part of the check: should a tool ever open the pipe,
    # this writer lets that open return instead of hanging the suite.
    writer = threading.Thread(target=lambda: open(fifo, "wb").close(), daemon=True)
    writer.start()

    result = await _call(_registry(root), name, {"path": "pipe", **extra})

    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)  # lets the writer finish
    writer.join(timeout=5)
    os.close(reader)
    assert result.is_error
    assert "not a regular file" in result.content


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("read_file", {"path": "link.txt"}),
        ("read_file", {"path": "linkdir/x.txt"}),
        ("list_files", {"path": "linkdir"}),
        ("edit_file", {"path": "link.txt", "old_string": "secret", "new_string": "leaked"}),
        ("edit_file", {"path": "linkdir/new.txt", "old_string": "", "new_string": "planted"}),
    ],
    ids=["read-file-link", "read-through-dir-link", "list-dir-link", "edit-file-link",
         "create-through-dir-link"],
)
async def test_file_tools_refuse_a_symlink_out_of_the_root(links, name, arguments):
    result = await _call(_registry(links), name, arguments)

    assert result.is_error
    assert "outside the workspace" in result.content
    assert "secret outside" not in result.content
    assert (links.parent / "outside.txt").read_text(encoding="utf-8") == "secret outside"
    assert not (links.parent / "outside_dir" / "new.txt").exists()


# --- what may hold secrets ---------------------------------------------------


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("read_file", {"path": ".env"}),
        ("read_file", {"path": ".envrc"}),
        ("read_file", {"path": "config/.env.local"}),
        ("read_file", {"path": ".git/config"}),
        ("read_file", {"path": "secret.txt"}),
        ("read_file", {"path": "logs/app.log"}),
        ("list_files", {"path": "logs"}),
        ("list_files", {"path": ".git"}),
        ("edit_file", {"path": ".env", "old_string": "sk-live-1", "new_string": "x"}),
        ("edit_file", {"path": ".env.production", "old_string": "", "new_string": "planted"}),
        ("edit_file", {"path": ".git/hooks/pre-commit", "old_string": "", "new_string": "planted"}),
        ("edit_file", {"path": "logs/new.log", "old_string": "", "new_string": "planted"}),
    ],
    ids=[
        "read-env", "read-envrc", "read-nested-env", "read-git-config", "read-gitignored",
        "read-in-gitignored-folder", "list-gitignored-folder", "list-git-folder",
        "edit-env", "create-env", "create-git-hook", "create-in-gitignored-folder",
    ],
)
async def test_file_tools_refuse_what_may_hold_secrets(secrets, name, arguments):
    result = await _call(_registry(secrets), name, arguments)

    assert result.is_error
    assert "off-limits" in result.content
    assert "sk-live" not in result.content
    assert (secrets / ".env").read_text(encoding="utf-8") == "API_KEY=sk-live-1\n"
    assert not (secrets / ".env.production").exists()
    assert not (secrets / ".git" / "hooks" / "pre-commit").exists()
    assert not (secrets / "logs" / "new.log").exists()


async def test_read_file_opens_an_env_template(secrets):
    result = await _call(_registry(secrets), "read_file", {"path": ".env.example"})

    assert not result.is_error
    assert result.content == "API_KEY=\n"


async def test_list_files_hides_what_the_agent_may_not_open(secrets):
    result = await _call(_registry(secrets), "list_files", {})

    assert not result.is_error
    lines = set(result.content.splitlines())
    assert lines.isdisjoint({".git/", ".env", ".envrc", "secret.txt", "logs/", "docs/"})
    assert {"src/", "config/", ".env.example", ".gitignore", "notes.txt"} <= lines


async def test_file_tools_open_gitignored_paths_the_owner_allows(secrets):
    registry = _registry(secrets, allowed=("docs/",))

    listing = await _call(registry, "list_files", {})
    read = await _call(registry, "read_file", {"path": "docs/plan.md"})
    edit = await _call(
        registry,
        "edit_file",
        {"path": "docs/plan.md", "old_string": "# Plan", "new_string": "# Plan v2"},
    )

    assert "docs/" in listing.content.splitlines()
    assert read.content == "# Plan\n"
    assert not edit.is_error
    assert (secrets / "docs" / "plan.md").read_text(encoding="utf-8") == "# Plan v2\n"


async def test_an_allowed_folder_still_keeps_env_files_off_limits(secrets):
    (secrets / "docs" / ".env").write_text("TOKEN=sk-live-6\n", encoding="utf-8")

    result = await _call(_registry(secrets, allowed=("docs/",)), "read_file", {"path": "docs/.env"})

    assert result.is_error
    assert "sk-live" not in result.content


async def test_file_tools_open_a_tracked_file_that_git_would_ignore(secrets):
    (secrets / "logs" / "kept.log").write_text("kept\n", encoding="utf-8")
    _git(secrets, "add", "-f", "logs/kept.log")

    result = await _call(_registry(secrets), "read_file", {"path": "logs/kept.log"})

    assert not result.is_error
    assert result.content == "kept\n"


@pytest.mark.parametrize(
    "name, arguments",
    [("read_file", {"path": "notes.txt"}), ("list_files", {})],
    ids=["read", "list"],
)
async def test_file_tools_refuse_when_git_cannot_answer(root, monkeypatch, name, arguments):
    registry = _registry(root)
    monkeypatch.setenv("GIT_DIR", str(root / "no-such-git-dir"))

    result = await _call(registry, name, arguments)

    assert result.is_error
    assert "hello" not in result.content


def test_a_workspace_must_be_inside_a_git_repository(tmp_path):
    with pytest.raises(RuntimeError, match="git"):
        Workspace(tmp_path)


@pytest.mark.parametrize("entry", ["../elsewhere/", "/etc/", ".env", "config/.env.local", ".git/"])
def test_a_workspace_refuses_an_allowed_path_that_cannot_apply(root, entry):
    with pytest.raises(RuntimeError, match=re.escape(entry)):
        Workspace(root, (entry,))


# --- list_files --------------------------------------------------------------


async def test_list_files_lists_entries_directories_first(root):
    result = await _call(_registry(root), "list_files", {"path": "."})

    assert not result.is_error
    lines = result.content.splitlines()
    assert lines[0] == "src/"  # the directory sorts before the files
    assert "notes.txt" in lines


async def test_list_files_defaults_to_the_root(root):
    result = await _call(_registry(root), "list_files", {})

    assert not result.is_error
    assert "notes.txt" in result.content


async def test_list_files_of_an_empty_directory_says_so(root):
    (root / "empty").mkdir()

    result = await _call(_registry(root), "list_files", {"path": "empty"})

    assert not result.is_error
    assert result.content == "(empty directory)"


async def test_list_files_of_a_missing_directory_is_explained(root):
    result = await _call(_registry(root), "list_files", {"path": "nope"})

    assert result.is_error
    assert "nope" in result.content


async def test_list_files_of_a_file_is_explained(root):
    result = await _call(_registry(root), "list_files", {"path": "notes.txt"})

    assert result.is_error
    assert "not a directory" in result.content


async def test_list_files_refuses_paths_outside_the_root(root):
    result = await _call(_registry(root), "list_files", {"path": ".."})

    assert result.is_error
    assert "outside the workspace" in result.content


async def test_list_files_caps_the_number_of_entries(root):
    for i in range(MAX_LIST_ENTRIES + 5):
        (root / f"f{i:04d}.txt").write_text("", encoding="utf-8")

    result = await _call(_registry(root), "list_files", {})

    assert not result.is_error
    lines = result.content.splitlines()
    assert len(lines) == MAX_LIST_ENTRIES + 1  # the entries plus the truncation note
    assert "Truncated" in lines[-1]


# --- edit_file ---------------------------------------------------------------


async def test_edit_file_replaces_a_unique_match(root):
    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "notes.txt", "old_string": "hello", "new_string": "hi"},
    )

    assert not result.is_error
    assert (root / "notes.txt").read_text(encoding="utf-8") == "hi\nworld\n"


async def test_edit_file_can_delete_text_with_an_empty_new_string(root):
    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "notes.txt", "old_string": "hello\n", "new_string": ""},
    )

    assert not result.is_error
    assert (root / "notes.txt").read_text(encoding="utf-8") == "world\n"


async def test_edit_file_requires_the_exact_text(root):
    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "notes.txt", "old_string": "HELLO", "new_string": "hi"},
    )

    assert result.is_error
    assert "not found" in result.content


async def test_edit_file_refuses_an_ambiguous_match(root):
    (root / "dup.txt").write_text("aa\naa\n", encoding="utf-8")

    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "dup.txt", "old_string": "aa", "new_string": "bb"},
    )

    assert result.is_error
    assert "more than once" in result.content
    assert (root / "dup.txt").read_text(encoding="utf-8") == "aa\naa\n"


async def test_edit_file_refuses_a_match_that_overlaps_another(root):
    # "pass, pass" starts at the first line and again at the second.
    (root / "stub.py").write_text("    pass\n    pass\n    pass\n", encoding="utf-8")

    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "stub.py", "old_string": "    pass\n    pass\n", "new_string": "    return\n"},
    )

    assert result.is_error
    assert "more than once" in result.content
    assert (root / "stub.py").read_text(encoding="utf-8") == "    pass\n    pass\n    pass\n"


async def test_edit_file_keeps_crlf_line_endings(root):
    (root / "win.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")

    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "win.txt", "old_string": "one\ntwo", "new_string": "ONE\nTWO"},
    )

    assert not result.is_error
    assert (root / "win.txt").read_bytes() == b"ONE\r\nTWO\r\nthree\r\n"


async def test_edit_file_follows_the_line_endings_most_of_the_file_uses(root):
    (root / "mixed.txt").write_bytes(b"one\ntwo\nthree\r\nfour\n")

    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "mixed.txt", "old_string": "one\ntwo", "new_string": "ONE\nTWO"},
    )

    assert not result.is_error
    assert (root / "mixed.txt").read_bytes() == b"ONE\nTWO\nthree\r\nfour\n"


async def test_edit_file_creates_a_new_file(root):
    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "src/util.py", "old_string": "", "new_string": "X = 1\n"},
    )

    assert not result.is_error
    assert (root / "src" / "util.py").read_text(encoding="utf-8") == "X = 1\n"


async def test_edit_file_creates_the_missing_folders_of_a_new_file(root):
    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "pkg/sub/mod.py", "old_string": "", "new_string": "Y = 2\n"},
    )

    assert not result.is_error
    assert (root / "pkg" / "sub" / "mod.py").read_text(encoding="utf-8") == "Y = 2\n"


async def test_edit_file_fills_an_existing_empty_file(root):
    (root / "src" / "__init__.py").write_text("", encoding="utf-8")

    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "src/__init__.py", "old_string": "", "new_string": "from .main import main\n"},
    )

    assert not result.is_error
    assert (root / "src" / "__init__.py").read_text(encoding="utf-8") == "from .main import main\n"


async def test_edit_file_will_not_overwrite_a_file_that_has_content(root):
    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "notes.txt", "old_string": "", "new_string": "hi"},
    )

    assert result.is_error
    assert "old_string is required" in result.content
    assert (root / "notes.txt").read_text(encoding="utf-8") == "hello\nworld\n"


async def test_edit_file_refuses_a_missing_new_string(root):
    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "notes.txt", "old_string": "hello"},
    )

    assert result.is_error
    assert "new_string is required" in result.content


async def test_edit_file_refuses_no_change(root):
    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "notes.txt", "old_string": "hello", "new_string": "hello"},
    )

    assert result.is_error
    assert "identical" in result.content


async def test_edit_file_requires_an_existing_file(root):
    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "nope.py", "old_string": "a", "new_string": "b"},
    )

    assert result.is_error
    assert "nope.py" in result.content


async def test_edit_file_refuses_paths_outside_the_root(root):
    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "../outside.txt", "old_string": "secret", "new_string": "leaked"},
    )

    assert result.is_error
    assert "outside the workspace" in result.content
    assert (root.parent / "outside.txt").read_text(encoding="utf-8") == "secret outside"


async def test_edit_file_will_not_create_a_file_outside_the_root(root):
    result = await _call(
        _registry(root),
        "edit_file",
        {"path": "../new.txt", "old_string": "", "new_string": "planted"},
    )

    assert result.is_error
    assert "outside the workspace" in result.content
    assert not (root.parent / "new.txt").exists()


async def test_edit_file_asks_the_owner_before_running(root):
    tool = EditFileTool(Workspace(root))
    call = ToolCall(
        id="c9",
        name="edit_file",
        arguments={"path": "notes.txt", "old_string": "hello", "new_string": "hi"},
    )

    assert isinstance(tool, ApprovalTool)
    card = tool.review(call)
    assert card["mode"] == "approval"
    assert card["tool_calls"][0]["call_id"] == "c9"


# --- build_tools -------------------------------------------------------------


def test_build_tools_registers_the_three_tools(root):
    registry = build_tools(_deps(str(root)))

    assert registry.names() == ["read_file", "list_files", "edit_file"]


async def test_build_tools_roots_the_tools_at_the_coding_dir(root):
    registry = build_tools(_deps(str(root)))

    result = await _call(registry, "read_file", {"path": "notes.txt"})

    assert not result.is_error
    assert result.content == "hello\nworld\n"


def test_build_tools_requires_a_coding_dir(root, monkeypatch):
    monkeypatch.chdir(root)  # a fallback to the working directory would find a workspace here

    with pytest.raises(RuntimeError, match="HARNESS_CODING_DIR"):
        build_tools(_deps(""))


@pytest.mark.parametrize("name", ["notes.txt", "missing"], ids=["a-file", "missing"])
def test_build_tools_refuses_a_coding_dir_that_is_not_a_folder(root, name):
    with pytest.raises(RuntimeError, match="HARNESS_CODING_DIR"):
        build_tools(_deps(str(root / name)))


def test_build_tools_refuses_a_coding_dir_outside_git(tmp_path):
    with pytest.raises(RuntimeError, match="git"):
        build_tools(_deps(str(tmp_path)))


async def test_build_tools_opens_the_gitignored_paths_the_setting_allows(secrets):
    registry = build_tools(_deps(str(secrets), allow_ignored=" docs/ , CLAUDE.md"))

    result = await _call(registry, "read_file", {"path": "docs/plan.md"})

    assert not result.is_error
    assert result.content == "# Plan\n"
