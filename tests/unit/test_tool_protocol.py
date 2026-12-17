"""Tool protocol and registry unit tests."""
from __future__ import annotations

import pytest
from harness.adapters.memory.in_memory import InMemoryLongTerm
from harness.adapters.tools.calculator import CalculatorTool
from harness.adapters.tools.remember import RememberTool
from harness.core.tools.base import ApprovalTool, approval_review
from harness.core.tools.registry import ToolRegistry
from harness.core.types import ToolCall


@pytest.mark.unit
def test_calculator_asks_for_no_approval():
    assert not isinstance(CalculatorTool(), ApprovalTool)


@pytest.mark.unit
def test_approval_review_shows_the_call():
    call = ToolCall("c1", "calculator", {"expression": "6*7"})

    assert approval_review(call) == {
        "mode": "approval",
        "tool_calls": [{"name": "calculator", "args": {"expression": "6*7"}, "call_id": "c1"}],
    }


@pytest.mark.unit
def test_remember_reviews_the_fact_it_would_save():
    call = ToolCall("c1", "remember", {"text": "likes tea"})

    assert RememberTool(InMemoryLongTerm()).review(call) == {
        "mode": "memory_proposal",
        "proposed": "likes tea",
        "call_id": "c1",
    }


@pytest.mark.unit
def test_registry_get_returns_tool():
    r = ToolRegistry()
    r.register(CalculatorTool())
    assert r.get("calculator") is not None


@pytest.mark.unit
def test_registry_get_returns_none_for_unknown():
    r = ToolRegistry()
    assert r.get("nonexistent") is None
