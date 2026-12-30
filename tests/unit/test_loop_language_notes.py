"""An agent's note for a language joins the prompt only while the visitor writes in it."""
from __future__ import annotations

import asyncio

import pytest
from langgraph.checkpoint.memory import MemorySaver

from harness.adapters.llm.fake import FakeLLMClient
from harness.adapters.tools.calculator import CalculatorTool
from harness.core.language import Language
from harness.core.tools.registry import ToolRegistry
from harness.core.types import LLMResponse, Message, Role, ToolCall
from harness.orchestration.loop import build_graph
from harness.security.visitor_text import VisitorLanguage

PROMPT = "You are a test agent."
GERMAN_NOTE = "Write 'Nutzer:innen'."


def _build(llm: FakeLLMClient, **agent):
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    return build_graph(
        llm, MemorySaver(), registry=registry, system_prompt=PROMPT, **agent
    )


async def _ask(graph, language: Language | None) -> None:
    """One message in the thread, judged to be in `language`; None as when no guard runs."""
    configurable: dict = {"thread_id": "t", "event_queue": asyncio.Queue()}
    if language is not None:
        configurable["visitor_language"] = VisitorLanguage(language)
    await graph.ainvoke(
        {
            "messages": [Message(role=Role.USER, content="hi")],
            "iteration": 0,
            "max_iterations": 3,
        },
        {"configurable": configurable},
    )


def _system_texts(llm: FakeLLMClient) -> list[list[str]]:
    """The system messages of each model call."""
    return [[m.content for m in call if m.role == Role.SYSTEM] for call in llm.calls]


async def test_a_german_visitor_gets_the_german_note_after_the_prompt():
    llm = FakeLLMClient([LLMResponse(text="ok")])
    graph = _build(llm, language_notes={"de": GERMAN_NOTE})

    await _ask(graph, "de")

    assert _system_texts(llm) == [["You are a test agent.\n\nWrite 'Nutzer:innen'."]]


@pytest.mark.parametrize("language", ["en", "es", "it", "fr", None])
async def test_a_visitor_in_another_language_gets_the_prompt_alone(language):
    llm = FakeLLMClient([LLMResponse(text="ok")])
    graph = _build(llm, language_notes={"de": GERMAN_NOTE})

    await _ask(graph, language)

    assert _system_texts(llm) == [["You are a test agent."]]


async def test_an_agent_without_notes_sends_a_german_visitor_the_prompt_alone():
    llm = FakeLLMClient([LLMResponse(text="ok")])
    graph = _build(llm)

    await _ask(graph, "de")

    assert _system_texts(llm) == [["You are a test agent."]]


async def test_the_answer_after_a_tool_call_still_has_the_note():
    call = ToolCall(id="c1", name="calculator", arguments={"expression": "6*7"})
    llm = FakeLLMClient([LLMResponse(text="", tool_calls=(call,)), LLMResponse(text="42")])
    graph = _build(llm, language_notes={"de": GERMAN_NOTE})

    await _ask(graph, "de")

    assert _system_texts(llm)[1] == ["You are a test agent.\n\nWrite 'Nutzer:innen'."]


async def test_the_note_is_gone_when_the_visitor_goes_on_in_french():
    llm = FakeLLMClient([LLMResponse(text="ok"), LLMResponse(text="ok")])
    graph = _build(llm, language_notes={"de": GERMAN_NOTE})

    await _ask(graph, "de")
    await _ask(graph, "fr")

    assert _system_texts(llm)[1] == ["You are a test agent."]
