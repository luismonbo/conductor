"""Tools for the coding agent: read, list and edit files in its workspace.

The workspace is HARNESS_CODING_DIR, and the agent does not start without one:
everything in it is the agent's to read, and to edit with the owner's approval,
so it is never a default. Every path the tools touch is resolved inside it and
refused outside it, and what may hold secrets is off-limits (Workspace):
HARNESS_CODING_ALLOW_IGNORED opens gitignored paths the owner chooses.
"""
from __future__ import annotations

from pathlib import Path

from harness.adapters.tools.files import EditFileTool, ListFilesTool, ReadFileTool
from harness.adapters.tools.workspace import Workspace
from harness.agents.definition import ToolDeps
from harness.core.tools.registry import ToolRegistry


def build_tools(deps: ToolDeps) -> ToolRegistry:
    """The coding agent's three file tools, rooted at its workspace."""
    settings = deps.settings
    if not settings.coding_dir:
        raise RuntimeError(
            "the coding agent needs its workspace: set HARNESS_CODING_DIR to the "
            "folder it may read and edit"
        )
    root = Path(settings.coding_dir)
    if not root.is_dir():
        raise RuntimeError(f"HARNESS_CODING_DIR is not a folder: {settings.coding_dir}")
    allowed = [entry for entry in settings.coding_allow_ignored.split(",") if entry.strip()]
    workspace = Workspace(root, allowed)
    registry = ToolRegistry()
    registry.register(ReadFileTool(workspace))
    registry.register(ListFilesTool(workspace))
    registry.register(EditFileTool(workspace))
    return registry
