"""A thread's messages are stored as they are appended, not saved whole at every step.

`messages` was an `operator.add` channel, and LangGraph stores a channel's whole value
each time it changes, so a thread's checkpoints grew with the square of its length. It is
now a DeltaChannel: a step stores only what it appended, and the whole list is saved
again every MESSAGES_SNAPSHOT_EVERY updates.
"""
from __future__ import annotations

import asyncio
import operator
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Annotated, Any, get_type_hints

import pytest
from langgraph.checkpoint.memory import MemorySaver
from typing_extensions import TypedDict

from harness.adapters.llm.fake import FakeLLMClient
from harness.adapters.tools.calculator import CalculatorTool
from harness.config.settings import Settings
from harness.core.tools.registry import ToolRegistry
from harness.core.types import LLMResponse, Message, Role, ToolCall
from harness.orchestration import loop
from harness.orchestration.storage import open_storage

TURNS = 60  # 120 updates to `messages`: past the first snapshot
QUESTION = "question {:02d}"
ANSWER = "x" * 5_000  # large enough that the messages, not the bookkeeping, set the size
THREAD = "t"
SHORT = 4  # turns: far from a snapshot
# Every turn updates `messages` at least twice (the question, the answer), so this many
# turns carry a thread past its first snapshot.
PAST_A_SNAPSHOT = loop.MESSAGES_SNAPSHOT_EVERY // 2 + 5


def _user(text: str) -> Message:
    return Message(role=Role.USER, content=text)


def _assistant(text: str) -> Message:
    return Message(role=Role.ASSISTANT, content=text)


def _plain_state() -> type:
    """The graph state as the previous release had it: `messages` an `operator.add`."""
    hints = get_type_hints(loop.GraphState, include_extras=True)
    hints["messages"] = Annotated[list[Message], operator.add]
    return TypedDict("PlainGraphState", hints)  # type: ignore[operator]


def _graph(checkpointer: Any, replies: list[LLMResponse], *, plain: bool = False):
    """The agent loop over `checkpointer`; `plain` builds it as the last release did."""
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    with pytest.MonkeyPatch.context() as patch:
        if plain:
            patch.setattr(loop, "GraphState", _plain_state())
        return loop.build_graph(
            llm=FakeLLMClient(replies), checkpointer=checkpointer, registry=registry,
            system_prompt="You are a test agent.",
        )


async def _ask(graph: Any, thread_id: str, questions: list[str]) -> None:
    for question in questions:
        queue: asyncio.Queue = asyncio.Queue()
        config = {"configurable": {"thread_id": thread_id, "event_queue": queue}}
        state = {"messages": [_user(question)], "iteration": 0, "max_iterations": 8}
        await graph.ainvoke(state, config)


async def _transcript(graph: Any, thread_id: str) -> list[tuple]:
    """What each message of the thread says, as the graph reads it back."""
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    return [
        (m.role, m.content, m.tool_call_id, m.name, list(m.tool_calls))
        for m in snapshot.values["messages"]
    ]


def _script(turns: int, first: int = 0) -> list[LLMResponse]:
    """A calculator call before every third answer, so the thread holds tool messages."""
    replies: list[LLMResponse] = []
    for i in range(first, first + turns):
        if i % 3 == 0:
            arguments = {"expression": "2+2"}
            call = ToolCall(id=f"call-{i}", name="calculator", arguments=arguments)
            replies.append(LLMResponse(text="", tool_calls=(call,)))
        replies.append(LLMResponse(text=f"answer {i}"))
    return replies


def _questions(first: int, last: int) -> list[str]:
    return [f"question {i}" for i in range(first, last)]


def _settings(checkpointer: str, url: str) -> Settings:
    return Settings(
        _env_file=None, api_key="test-key", input_guard_enabled=False,
        checkpointer=checkpointer, checkpointer_url=url,
    )


@pytest.fixture(params=["sqlite", "postgres"])
def storage_settings(request, tmp_path) -> Settings:
    """Settings for each checkpointer the harness runs on (Postgres skips without one)."""
    if request.param == "sqlite":
        return _settings("sqlite", str(tmp_path / "h.sqlite"))
    return _settings("postgres", request.getfixturevalue("postgres_dsn"))


def _stored_bytes(path: Path) -> int:
    """What the SQLite checkpointer holds for its threads: checkpoints and writes."""
    with closing(sqlite3.connect(path)) as conn:
        (checkpoints,) = conn.execute(
            "SELECT COALESCE(SUM(LENGTH(checkpoint)), 0) FROM checkpoints"
        ).fetchone()
        (writes,) = conn.execute(
            "SELECT COALESCE(SUM(LENGTH(value)), 0) FROM writes"
        ).fetchone()
    return checkpoints + writes


async def _plain_control(written: int, continued: int) -> tuple[list[tuple], list[tuple]]:
    """The thread on the plain channel: after `written` turns, and `continued` more."""
    graph = _graph(MemorySaver(), _script(written + continued), plain=True)
    await _ask(graph, THREAD, _questions(0, written))
    after_written = await _transcript(graph, THREAD)
    await _ask(graph, THREAD, _questions(written, written + continued))
    return after_written, await _transcript(graph, THREAD)


async def _write(settings: Settings, *, plain: bool, turns: int) -> None:
    """`turns` turns of the thread, written by one release and then closed."""
    storage = await open_storage(settings)
    try:
        graph = _graph(storage.checkpointer, _script(turns), plain=plain)
        await _ask(graph, THREAD, _questions(0, turns))
    finally:
        await storage.aclose()


async def _read_then_continue(
    settings: Settings, *, plain: bool, written: int, continued: int
) -> tuple[list[tuple], list[tuple]]:
    """The thread as a release reads it (`written` turns), then after `continued` more."""
    storage = await open_storage(settings)
    try:
        replies = _script(continued, first=written)
        graph = _graph(storage.checkpointer, replies, plain=plain)
        found = await _transcript(graph, THREAD)
        await _ask(graph, THREAD, _questions(written, written + continued))
        return found, await _transcript(graph, THREAD)
    finally:
        await storage.aclose()


# --- the reducer ---------------------------------------------------------------


def test_the_reducer_appends_in_order_and_leaves_what_it_was_given_alone():
    state = [_user("q1")]
    writes = [[_assistant("a1")], [_user("q2")]]

    merged = loop.append_messages(state, writes)

    assert [m.content for m in merged] == ["q1", "a1", "q2"]
    assert state == [_user("q1")]
    assert writes == [[_assistant("a1")], [_user("q2")]]


def test_the_reducer_gives_the_same_list_however_the_writes_are_batched():
    """LangGraph replays stored writes in batches of its own choosing."""
    first, second, third = [_user("q1")], [_assistant("a1")], [_user("q2")]

    at_once = loop.append_messages([], [first, second, third])
    one_by_one = loop.append_messages(
        loop.append_messages(loop.append_messages([], [first]), [second]), [third]
    )
    in_two = loop.append_messages(loop.append_messages([], [first, second]), [third])

    assert at_once == one_by_one == in_two


# --- what is stored ------------------------------------------------------------


async def test_a_long_thread_is_stored_in_a_few_times_its_messages_size(tmp_path):
    path = tmp_path / "h.sqlite"
    storage = await open_storage(_settings("sqlite", str(path)))
    try:
        graph = _graph(storage.checkpointer, [LLMResponse(text=ANSWER)] * TURNS)
        await _ask(graph, "t1", [QUESTION.format(i) for i in range(TURNS)])
    finally:
        await storage.aclose()

    payload = TURNS * (len(QUESTION.format(0)) + len(ANSWER))
    # Saving the whole list at every step stores over a hundred times the payload here;
    # the appended messages, one snapshot and the bookkeeping come to under three.
    assert _stored_bytes(path) < 5 * payload


# --- what is read --------------------------------------------------------------


async def test_a_thread_holds_the_same_messages_as_on_the_plain_channel():
    new = _graph(MemorySaver(), _script(8))
    plain = _graph(MemorySaver(), _script(8), plain=True)

    await _ask(new, THREAD, _questions(0, 8))
    await _ask(plain, THREAD, _questions(0, 8))

    transcript = await _transcript(new, THREAD)
    assert transcript == await _transcript(plain, THREAD)
    assert any(role == Role.TOOL for role, *_ in transcript)


@pytest.mark.parametrize(
    ("written", "continued"),
    [(SHORT, SHORT), (SHORT, PAST_A_SNAPSHOT)],
    ids=["continued-briefly", "continued-past-a-snapshot"],
)
async def test_a_thread_begun_on_the_plain_channel_continues_on_the_new_one(
    storage_settings, written, continued
):
    """What the first start after the release finds: threads the last release wrote."""
    await _write(storage_settings, plain=True, turns=written)
    expected_found, expected_end = await _plain_control(written, continued)

    found, end = await _read_then_continue(
        storage_settings, plain=False, written=written, continued=continued
    )

    assert found == expected_found
    assert end == expected_end


@pytest.mark.parametrize(
    ("written", "continued"),
    [(SHORT, SHORT), (PAST_A_SNAPSHOT, SHORT)],
    ids=["written-before-a-snapshot", "written-past-a-snapshot"],
)
async def test_the_previous_release_reads_and_continues_a_thread_the_new_one_wrote(
    storage_settings, written, continued
):
    """The rollback: the release before this one must keep a thread written after it."""
    await _write(storage_settings, plain=False, turns=written)
    expected_found, expected_end = await _plain_control(written, continued)

    found, end = await _read_then_continue(
        storage_settings, plain=True, written=written, continued=continued
    )

    assert found == expected_found
    assert end == expected_end
