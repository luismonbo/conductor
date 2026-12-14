"""The coding agent's workspace: the one folder its file tools may touch, and
what inside it they may not.

Every path is resolved inside the root and refused outside it (a `..` escape,
an absolute path, a symlink out). Inside it, what may hold secrets is
off-limits to reading, listing and editing:

- anything in a `.git` folder: its config can hold a token, its hooks run code;
- `.env` files of any name (`.env`, `.env.local`, `.envrc`), except templates
  such as `.env.example`;
- what git ignores, unless the owner allows it (HARNESS_CODING_ALLOW_IGNORED):
  local secrets live in files kept out of the repository. A file git tracks is
  never ignored.

So the root must be inside a git repository, and a path git cannot answer for
is refused. The checks use the resolved path: a link to a secret is refused
like the secret itself.
"""
from __future__ import annotations

import os
import subprocess
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from harness.core.tools.base import ToolError

# Templates list a project's variables without their values.
_ENV_TEMPLATES = (".example", ".sample", ".template")
# git answers in milliseconds; past this the path is refused rather than waited on.
_GIT_TIMEOUT_SECONDS = 10


def _holds_secrets(rel: PurePosixPath) -> bool:
    """Whether `rel` is in a .git folder, or is or is in a .env file or folder."""
    return any(
        part == ".git" or (part.startswith(".env") and not part.endswith(_ENV_TEMPLATES))
        for part in rel.parts
    )


class Workspace:
    """The root folder the file tools work in, and the paths in it they may open."""

    def __init__(self, root: Path, allowed_ignored: Iterable[str] = ()) -> None:
        self.root = root.resolve()
        inside = self._git(["rev-parse", "--is-inside-work-tree"])
        if inside is None or inside.returncode != 0 or inside.stdout.strip() != b"true":
            raise RuntimeError(
                "the coding agent's workspace must be inside a git repository, whose "
                f".gitignore says what the agent may not open: {self.root}"
            )
        self._allowed = tuple(_allowed_path(entry) for entry in allowed_ignored)

    def path(self, raw: str) -> Path:
        """The path `raw` names, resolved, or a ToolError when the tools may not open it."""
        resolved = self._inside(raw)
        rel = PurePosixPath(resolved.relative_to(self.root).as_posix())
        if _holds_secrets(rel):
            raise ToolError(f"{raw!r} is off-limits: .git and .env files may hold secrets")
        ignored = self._ignored([rel])
        if ignored is None:
            raise ToolError(f"{raw!r} is off-limits: git could not say whether it ignores it")
        if ignored:
            raise ToolError(f"{raw!r} is off-limits: git ignores it")
        return resolved

    def visible(self, entries: Iterable[Path]) -> list[Path]:
        """The entries of a folder in the root that the tools may open; a listing
        shows only these."""
        rels = {entry: PurePosixPath(entry.relative_to(self.root).as_posix()) for entry in entries}
        candidates = [entry for entry, rel in rels.items() if not _holds_secrets(rel)]
        ignored = self._ignored([rels[entry] for entry in candidates])
        if ignored is None:
            raise ToolError("git could not say what it ignores here, so nothing is listed")
        return [entry for entry in candidates if rels[entry] not in ignored]

    def _inside(self, raw: str) -> Path:
        """The path `raw` names inside the root, or a ToolError when it escapes.

        resolve() follows symlinks, so a link inside the root pointing out is
        caught here too.
        """
        candidate = Path(raw)
        path = candidate if candidate.is_absolute() else self.root / candidate
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root):
            raise ToolError(f"{raw!r} is outside the workspace")
        return resolved

    def _ignored(self, rels: list[PurePosixPath]) -> set[PurePosixPath] | None:
        """Which of `rels` git ignores and the owner did not allow; None when git
        could not answer."""
        candidates = [
            rel for rel in rels
            if rel.parts and not any(rel.is_relative_to(allowed) for allowed in self._allowed)
        ]
        if not candidates:
            return set()
        names = b"".join(os.fsencode(str(rel)) + b"\0" for rel in candidates)
        result = self._git(["check-ignore", "--stdin", "-z"], stdin=names)
        # 0: some are ignored, 1: none are; anything else is an error.
        if result is None or result.returncode not in (0, 1):
            return None
        return {PurePosixPath(os.fsdecode(name)) for name in result.stdout.split(b"\0") if name}

    def _git(
        self, args: list[str], stdin: bytes | None = None
    ) -> subprocess.CompletedProcess[bytes] | None:
        """git run in the root, or None when it could not run at all."""
        try:
            return subprocess.run(
                ["git", *args],
                cwd=self.root,
                input=stdin,
                capture_output=True,
                timeout=_GIT_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None


def _allowed_path(entry: str) -> PurePosixPath:
    """One HARNESS_CODING_ALLOW_IGNORED entry: a file, or a folder and all it holds."""
    path = PurePosixPath(entry.strip())
    if not path.parts or path.is_absolute() or ".." in path.parts or _holds_secrets(path):
        raise RuntimeError(
            f"HARNESS_CODING_ALLOW_IGNORED entry {entry!r} cannot apply: give a path "
            "inside the workspace; .git and .env files stay off-limits"
        )
    return path
