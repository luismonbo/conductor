"""The registry refuses a tool that may change something and has no way to ask.

A tool says whether it only reads, MCP's convention (`readOnlyHint`): without saying so
it counts as one that may change things, and then it needs a review(), which returns a
card to ask a person or None to run unasked. So a tool that forgets cannot end up
running unasked by accident.
"""
from __future__ import annotations

import re

import pytest

from harness.core.tools.registry import ToolRegistry
from harness.core.types import ToolCall, ToolSpec


class _Tool:
    def __init__(self, *, read_only: bool) -> None:
        self._read_only = read_only

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="delete_all",
            description="x",
            parameters={"type": "object", "properties": {}},
            read_only=self._read_only,
        )

    async def run(self, arguments: dict) -> str:
        return "ran"


class _ToolWithAReview(_Tool):
    def review(self, call: ToolCall) -> dict | None:
        return None


_REFUSAL = (
    "Tool 'delete_all' may change something but has no review(): set read_only=True in "
    "its spec if it only reads, or add a review() that returns None to run without asking"
)


def test_a_tool_spec_may_change_things_unless_it_says_it_only_reads():
    spec = ToolSpec(name="x", description="y", parameters={})

    assert spec.read_only is False


def test_a_tool_that_only_reads_is_registered():
    registry = ToolRegistry()

    registry.register(_Tool(read_only=True))

    assert registry.names() == ["delete_all"]


def test_a_tool_that_may_change_things_is_registered_when_it_has_a_review():
    registry = ToolRegistry()

    registry.register(_ToolWithAReview(read_only=False))

    assert registry.names() == ["delete_all"]


def test_a_tool_that_may_change_things_and_has_no_review_is_refused():
    registry = ToolRegistry()

    with pytest.raises(ValueError, match=f"^{re.escape(_REFUSAL)}$"):
        registry.register(_Tool(read_only=False))


def test_a_refused_tool_is_not_registered():
    registry = ToolRegistry()
    with pytest.raises(ValueError, match=f"^{re.escape(_REFUSAL)}$"):
        registry.register(_Tool(read_only=False))

    assert registry.names() == []
