"""Tool protocol. Each concrete tool implements this in adapters/tools/.

A tool exposes a JSON-schema spec (handed to the model) and an async run().
The agent never references a tool by name in code — it asks the ToolRegistry
for specs and dispatches results by id. Adding a tool is adding a file plus a
registration call; the agent loop is never edited. A tool whose calls may need a
person's approval first also has a review(): see ApprovalTool.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from harness.core.types import ToolCall, ToolSpec


class ToolError(Exception):
    """A tool failure whose message the model may read.

    Raise it for something the model can act on: a missing argument, a
    collection it may not search. Any other exception from run() reaches the
    model only as "Tool '<name>' failed." (ToolRegistry.dispatch): its text may
    carry internals (a provider's error body, a path) the model could repeat
    to a visitor.
    """


@runtime_checkable
class Tool(Protocol):
    @property
    def spec(self) -> ToolSpec: ...

    async def run(self, arguments: dict[str, Any]) -> str:
        """Execute and return a string result. Raise ToolError for a failure the
        model should read; the registry masks any other exception, so one bad
        tool can't crash the agent loop or leak its internals."""
        ...


@runtime_checkable
class ApprovalTool(Tool, Protocol):
    """A tool whose calls may need a person's approval before they run.

    The loop asks review() once for each call, when the model makes it, and stores
    the answer with the call. review() returns the card a person answers, or None
    when this call may run without asking, so whether a call needs approval can depend
    on its arguments. approval_review() builds the generic card.

    The contract of review():
    - It is a plain function: an `async def` returns a coroutine, which is refused.
    - Its card is a dict of plain JSON, with a "mode" the UI draws ("approval" and
      "memory_proposal"; a new mode needs a UI change). The card is stored in the
      checkpoint and sent to the browser, so NaN and anything that is not JSON are
      refused too. A card that is refused fails the turn before any call of it runs.
    - A condition it expects (a file its card would show is missing) falls back to
      the generic card: the call is checked again when it runs.

    A tool without review() never asks, and the registry accepts it only when its spec
    says read_only (ToolSpec). A tool that may change something and should run
    without asking has a review() that returns None.
    """

    def review(self, call: ToolCall) -> dict[str, Any] | None: ...


def approval_review(call: ToolCall) -> dict[str, Any]:
    """The generic card for `call`: the tool's name and the arguments it was given."""
    return {
        "mode": "approval",
        "tool_calls": [{"name": call.name, "args": call.arguments, "call_id": call.id}],
    }
