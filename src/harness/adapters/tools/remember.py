"""A tool that lets the agent persist facts to long-term memory.

HITL: review() is the card the graph's approval gate shows before this tool runs,
so the user can approve, deny, or give feedback. This tool only runs after the user
approves.
"""
from __future__ import annotations

from typing import Any

from harness.core.memory.store import LongTermMemory
from harness.core.tools.base import ToolError
from harness.core.types import ToolCall, ToolSpec


class RememberTool:
    def __init__(self, memory: LongTermMemory) -> None:
        self._memory = memory

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="remember",
            description=(
                "Save a fact about the user to long-term memory — their name, "
                "location, job title, preferences, or ongoing projects. Call "
                "this whenever the user shares personal information that should "
                "be recalled in future conversations."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The fact to store, written as a clear statement",
                    },
                },
                "required": ["text"],
            },
        )

    def review(self, call: ToolCall) -> dict[str, Any]:
        """The card shown before the fact is saved: the fact, as the model worded it."""
        return {
            "mode": "memory_proposal",
            "proposed": call.arguments.get("text", ""),
            "call_id": call.id,
        }

    async def run(self, arguments: dict[str, Any]) -> str:
        text = arguments.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ToolError("text is required: the fact to remember, as a clear statement")
        memory_id = await self._memory.write(text)
        return f"Remembered (id={memory_id})."
