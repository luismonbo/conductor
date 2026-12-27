"""What the approval gate asks a human, and what one answer may let run.

Each call that needs approval gets its own review, and calls run in the model's
order. An answer decides only the call it was given for, whatever tools a restarted
process registers, and never a call of a later turn.
"""
from __future__ import annotations

import asyncio
import gc
import warnings

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from harness.adapters.llm.fake import FakeLLMClient
from harness.adapters.memory.in_memory import InMemoryLongTerm
from harness.adapters.tools.calculator import CalculatorTool
from harness.adapters.tools.remember import RememberTool
from harness.core.tools.base import approval_review
from harness.core.tools.registry import ToolRegistry
from harness.core.types import LLMResponse, Message, Role, ToolCall, ToolSpec
from harness.orchestration.loop import _NO_RESULT, build_graph

_APPROVE = Command(resume={"action": "approve"})
_DENY = Command(resume={"action": "deny"})


class _ApprovableCalculator(CalculatorTool):
    def review(self, call: ToolCall) -> dict:
        return approval_review(call)


class _CustomReviewCalculator(CalculatorTool):
    """A tool that shows the person its own card, not the generic one."""

    def review(self, call: ToolCall) -> dict:
        return {"mode": "custom", "detail": call.arguments["expression"]}


class _AsksUnlessItIsOnePlusOne(CalculatorTool):
    """Whether a call needs approval may depend on its arguments."""

    def review(self, call: ToolCall) -> dict | None:
        if call.arguments == {"expression": "1+1"}:
            return None
        return approval_review(call)


class _CountingCalculator(CalculatorTool):
    def __init__(self) -> None:
        self.runs = 0

    async def run(self, arguments: dict) -> str:
        self.runs += 1
        return await super().run(arguments)


class _ToolNamed:
    """A tool that only has a name: no review, so it asks for nothing."""

    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self._name,
            description="x",
            parameters={"type": "object", "properties": {}},
            read_only=True,
        )

    async def run(self, arguments: dict) -> str:
        return "ran"


class _ReviewRaises(_ToolNamed):
    def review(self, call: ToolCall) -> dict:
        raise RuntimeError("review failed")


class _ReviewReturns(_ToolNamed):
    """A tool whose review returns what it was given, however unfit for a card."""

    def __init__(self, name: str, card: object) -> None:
        super().__init__(name)
        self._card = card

    def review(self, call: ToolCall):
        return self._card


class _AsyncReview(_ToolNamed):
    async def review(self, call: ToolCall) -> dict:
        return approval_review(call)


def _approval_card(call_id: str) -> dict:
    """The generic card for the calculator call `_calculate(call_id)`."""
    return {
        "mode": "approval",
        "tool_calls": [
            {"name": "calculator", "args": {"expression": "6*7"}, "call_id": call_id}
        ],
    }


def _remember(call_id: str, text: str) -> ToolCall:
    return ToolCall(id=call_id, name="remember", arguments={"text": text})


def _calculate(call_id: str) -> ToolCall:
    return ToolCall(id=call_id, name="calculator", arguments={"expression": "6*7"})


def _calls(*tool_calls: ToolCall) -> LLMResponse:
    return LLMResponse(text="", tool_calls=tool_calls)


def _build(responses: list[LLMResponse], *tools, checkpointer: MemorySaver | None = None):
    """A graph over `tools`. Two graphs on one checkpointer model a restart of the
    process: the thread is the same, the tools registered may not be."""
    return _build_on(FakeLLMClient(responses), *tools, checkpointer=checkpointer)


def _build_on(llm: FakeLLMClient, *tools, checkpointer: MemorySaver | None = None):
    """A graph over `tools` on `llm`, whose `calls` show what the model was sent."""
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return build_graph(
        llm=llm, checkpointer=checkpointer or MemorySaver(),
        registry=registry, system_prompt="You are a test agent.",
    )


def _graph(responses: list[LLMResponse], memory: InMemoryLongTerm, calculator: CalculatorTool):
    return _build(responses, calculator, RememberTool(memory))


def _config() -> dict:
    return {"configurable": {"thread_id": "t", "event_queue": asyncio.Queue()}}


def _turn(text: str) -> dict:
    """A new user turn, as POST /chat/stream starts one."""
    return {
        "messages": [Message(role=Role.USER, content=text)],
        "iteration": 0,
        "max_iterations": 8,
    }


def _tool_results(result: dict) -> dict[str, str]:
    """call id -> what the model was told about that call."""
    return {
        m.tool_call_id: m.content for m in result["messages"] if m.role == Role.TOOL
    }


async def _remembered(memory: InMemoryLongTerm) -> set[str]:
    return {hit.text for hit in await memory.search("anything", k=50)}


def _pending(result: dict) -> list[dict]:
    """The payloads of the interrupts the run is paused on."""
    return [interrupt.value for interrupt in result.get("__interrupt__", ())]


# --- An answer applies only to its own turn ---------------------------------------


async def test_a_denied_proposal_does_not_reject_the_next_tool_call_of_the_run():
    memory = InMemoryLongTerm()
    graph = _graph(
        [_calls(_remember("c1", "likes tea")), _calls(_calculate("c2")), LLMResponse(text="done")],
        memory, CalculatorTool(),
    )
    config = _config()
    await graph.ainvoke(_turn("remember I like tea, then work out 6*7"), config)

    result = await graph.ainvoke(_DENY, config)

    assert _tool_results(result)["c2"] == "42"


async def test_a_denied_proposal_does_not_reject_tool_calls_on_a_later_turn():
    memory = InMemoryLongTerm()
    graph = _graph(
        [
            _calls(_remember("c1", "likes tea")),
            LLMResponse(text="Okay, I won't save that."),
            _calls(_calculate("c2")),
            LLMResponse(text="42"),
        ],
        memory, CalculatorTool(),
    )
    config = _config()
    await graph.ainvoke(_turn("remember I like tea"), config)
    await graph.ainvoke(_DENY, config)

    result = await graph.ainvoke(_turn("what is 6*7?"), config)

    assert _tool_results(result)["c2"] == "42"


# --- Each call that needs approval is reviewed and answered on its own --------------


def _two_proposals(memory: InMemoryLongTerm):
    return _graph(
        [
            _calls(_remember("c1", "likes tea"), _remember("c2", "lives in Rome")),
            LLMResponse(text="Noted."),
        ],
        memory, CalculatorTool(),
    )


async def test_every_remember_call_of_a_turn_is_proposed():
    graph = _two_proposals(InMemoryLongTerm())
    config = _config()

    first = await graph.ainvoke(_turn("remember two things"), config)
    second = await graph.ainvoke(_APPROVE, config)

    assert _pending(first) == [
        {"mode": "memory_proposal", "proposed": "likes tea", "call_id": "c1"}
    ]
    assert _pending(second) == [
        {"mode": "memory_proposal", "proposed": "lives in Rome", "call_id": "c2"}
    ]


async def test_an_approved_call_runs_before_the_next_card():
    memory = InMemoryLongTerm()
    graph = _two_proposals(memory)
    config = _config()
    await graph.ainvoke(_turn("remember two things"), config)

    after_first_approval = await graph.ainvoke(_APPROVE, config)
    remembered_after_first_approval = await _remembered(memory)
    await graph.ainvoke(_APPROVE, config)

    assert remembered_after_first_approval == {"likes tea"}
    assert _pending(after_first_approval) == [
        {"mode": "memory_proposal", "proposed": "lives in Rome", "call_id": "c2"}
    ]
    assert await _remembered(memory) == {"likes tea", "lives in Rome"}


async def test_denying_a_call_rejects_only_that_call():
    memory = InMemoryLongTerm()
    graph = _two_proposals(memory)
    config = _config()
    await graph.ainvoke(_turn("remember two things"), config)
    await graph.ainvoke(_APPROVE, config)

    result = await graph.ainvoke(_DENY, config)

    assert await _remembered(memory) == {"likes tea"}
    assert "Remembered" in _tool_results(result)["c1"]
    assert _tool_results(result)["c2"] == "Rejected by user."


async def test_feedback_reaches_only_the_call_it_was_given_for():
    graph = _graph(
        [_calls(_calculate("c1"), _calculate("c2")), LLMResponse(text="Done.")],
        InMemoryLongTerm(), _ApprovableCalculator(),
    )
    config = _config()
    await graph.ainvoke(_turn("work it out twice"), config)
    await graph.ainvoke(Command(resume={"action": "feedback", "feedback": "use 7*6"}), config)

    result = await graph.ainvoke(_APPROVE, config)

    results = _tool_results(result)
    assert "use 7*6" in results["c1"]
    assert results["c2"] == "42"


# --- Calls run in the model's order -----------------------------------------------------


async def test_calls_before_a_gated_call_run_before_its_card():
    graph = _graph(
        [_calls(_calculate("c1"), _remember("c2", "likes tea")), LLMResponse(text="Done.")],
        InMemoryLongTerm(), CalculatorTool(),
    )
    config = _config()

    first = await graph.ainvoke(_turn("work out 6*7 and remember I like tea"), config)

    assert _pending(first) == [
        {"mode": "memory_proposal", "proposed": "likes tea", "call_id": "c2"}
    ]
    assert _tool_results(first) == {"c1": "42"}
    streamed = [(e.call_id, e.text) for e in _drain(config) if e.type == "tool_result"]
    assert streamed == [("c1", "42")]


def _remember_then_calculate():
    """A turn whose first call waits for its card and whose second needs none."""
    return _graph(
        [_calls(_remember("c1", "likes tea"), _calculate("c2")), LLMResponse(text="Done.")],
        InMemoryLongTerm(), CalculatorTool(),
    )


async def test_a_gated_call_holds_back_the_calls_after_it():
    """In the model's order, so an edit that waits for its card is not run past by the
    test run the model asked for after it."""
    graph = _remember_then_calculate()
    config = _config()
    first = await graph.ainvoke(_turn("remember I like tea, then work out 6*7"), config)

    result = await graph.ainvoke(_APPROVE, config)

    assert "c2" not in _tool_results(first)
    assert _tool_results(result)["c2"] == "42"


async def test_calls_after_a_denied_call_still_run():
    graph = _remember_then_calculate()
    config = _config()
    await graph.ainvoke(_turn("remember I like tea, then work out 6*7"), config)

    result = await graph.ainvoke(_DENY, config)

    assert _tool_results(result)["c1"] == "Rejected by user."
    assert _tool_results(result)["c2"] == "42"


async def test_a_call_waiting_for_its_card_writes_no_messages():
    """Nothing ran, so nothing is written: an empty write would still count as an update
    of the messages channel, and bring its next snapshot closer."""
    graph = _build(
        [_calls(_remember("c1", "likes tea")), LLMResponse(text="Done.")],
        RememberTool(InMemoryLongTerm()),
    )
    config = _config()

    await graph.ainvoke(_turn("remember I like tea"), config)

    [before_the_tools_ran] = [
        state async for state in graph.aget_state_history(config)
        if state.next == ("execute_tools",)
    ]
    [tools] = before_the_tools_ran.tasks
    assert "messages" not in (tools.result or {})


async def test_a_turn_abandoned_midway_keeps_the_results_of_calls_that_ran():
    """The person writes again while the turn waits on a card. The call that ran keeps
    its result and the one that did not gets the placeholder, so the next model call
    is sent a transcript a provider accepts."""
    llm = FakeLLMClient(
        [_calls(_calculate("c1"), _remember("c2", "likes tea")), LLMResponse(text="Okay.")]
    )
    graph = _build_on(llm, CalculatorTool(), RememberTool(InMemoryLongTerm()))
    config = _config()
    await graph.ainvoke(_turn("work out 6*7 and remember I like tea"), config)

    await graph.ainvoke(_turn("never mind"), config)

    sent = [(m.tool_call_id, m.content) for m in llm.calls[-1] if m.role == Role.TOOL]
    assert sent == [("c1", "42"), ("c2", _NO_RESULT)]


async def test_proposals_that_share_a_call_id_are_each_reviewed():
    """A provider may repeat a tool-call id: approving one call must not approve its twin."""
    memory = InMemoryLongTerm()
    graph = _graph(
        [
            _calls(_remember("c1", "likes tea"), _remember("c1", "lives in Rome")),
            LLMResponse(text="Noted."),
        ],
        memory, CalculatorTool(),
    )
    config = _config()
    await graph.ainvoke(_turn("remember two things"), config)

    after_one_approval = await graph.ainvoke(_APPROVE, config)

    assert _pending(after_one_approval) == [
        {"mode": "memory_proposal", "proposed": "lives in Rome", "call_id": "c1"}
    ]
    assert await _remembered(memory) == {"likes tea"}


async def test_a_memory_proposal_does_not_cover_another_call_that_needs_approval():
    memory = InMemoryLongTerm()
    graph = _graph(
        [_calls(_remember("c1", "likes tea"), _calculate("c2")), LLMResponse(text="Done.")],
        memory, _ApprovableCalculator(),
    )
    config = _config()
    await graph.ainvoke(_turn("remember I like tea and work out 6*7"), config)

    after_memory_approval = await graph.ainvoke(_APPROVE, config)

    assert _pending(after_memory_approval) == [
        {
            "mode": "approval",
            "tool_calls": [
                {"name": "calculator", "args": {"expression": "6*7"}, "call_id": "c2"}
            ],
        }
    ]
    assert await _remembered(memory) == {"likes tea"}


async def test_each_call_that_needs_approval_gets_its_own_review():
    graph = _graph(
        [_calls(_calculate("c1"), _calculate("c2")), LLMResponse(text="Done.")],
        InMemoryLongTerm(), _ApprovableCalculator(),
    )
    config = _config()

    first = await graph.ainvoke(_turn("work it out twice"), config)
    second = await graph.ainvoke(_APPROVE, config)

    assert _pending(first) == [_approval_card("c1")]
    assert _pending(second) == [_approval_card("c2")]


# --- A tool supplies its own review ----------------------------------------------------


async def test_a_tool_supplies_its_own_review():
    graph = _build(
        [_calls(_calculate("c1")), LLMResponse(text="Done.")], _CustomReviewCalculator()
    )

    result = await graph.ainvoke(_turn("work out 6*7"), _config())

    assert _pending(result) == [{"mode": "custom", "detail": "6*7"}]


async def test_a_call_whose_review_is_none_runs_without_asking():
    one_plus_one = ToolCall(id="c1", name="calculator", arguments={"expression": "1+1"})
    graph = _build(
        [_calls(one_plus_one), LLMResponse(text="Done.")], _AsksUnlessItIsOnePlusOne()
    )

    result = await graph.ainvoke(_turn("what is 1+1?"), _config())

    assert not result.get("__interrupt__")
    assert _tool_results(result)["c1"] == "2"


async def test_a_tool_named_remember_without_a_review_asks_nothing():
    """The loop names no tool: `remember` is gated by its own review, not by its name."""
    graph = _build(
        [_calls(_remember("c1", "likes tea")), LLMResponse(text="Done.")], _ToolNamed("remember")
    )

    result = await graph.ainvoke(_turn("remember I like tea"), _config())

    assert not result.get("__interrupt__")
    assert _tool_results(result)["c1"] == "ran"


async def test_a_review_that_raises_runs_nothing():
    """A tool whose review fails must not leave the gate open: the run fails, and no
    call of the turn has run, the ungated call before it included."""
    calculator = _CountingCalculator()
    risky = ToolCall(id="c2", name="risky", arguments={})
    graph = _build([_calls(_calculate("c1"), risky)], calculator, _ReviewRaises("risky"))
    config = _config()

    with pytest.raises(RuntimeError, match="review failed"):
        await graph.ainvoke(_turn("work out 6*7, then take the risk"), config)

    assert calculator.runs == 0
    assert [e for e in _drain(config) if e.type == "tool_result"] == []


_NOT_A_CARD = "review() of tool 'risky' must return a dict or None, not {}"
_NOT_PLAIN_JSON = "review() of tool 'risky' returned a card that is not plain JSON"
_ASYNC_REVIEW = (
    "review() of tool 'risky' is async: it must be a plain function that returns its card"
)


async def _failed_with(graph, config: dict, text: str) -> str:
    """The message of the TypeError the turn fails with. Not `match=`: LangGraph adds a
    note naming the task, and `match=` would read it as part of the message."""
    with pytest.raises(TypeError) as raised:
        await graph.ainvoke(_turn(text), config)
    return str(raised.value)


@pytest.mark.parametrize(
    ("card", "message"),
    [
        pytest.param("approve this?", _NOT_A_CARD.format("str"), id="a-string"),
        pytest.param(["approve this?"], _NOT_A_CARD.format("list"), id="a-list"),
        pytest.param(5, _NOT_A_CARD.format("int"), id="a-number"),
        pytest.param(True, _NOT_A_CARD.format("bool"), id="a-boolean"),
        pytest.param({"mode": "x", "when": object()}, _NOT_PLAIN_JSON, id="an-object"),
        pytest.param({"mode": "x", "tags": {"a"}}, _NOT_PLAIN_JSON, id="a-set"),
        pytest.param({"mode": "x", "n": float("nan")}, _NOT_PLAIN_JSON, id="nan"),
        pytest.param({"mode": "x", "n": float("inf")}, _NOT_PLAIN_JSON, id="infinity"),
    ],
)
async def test_a_review_that_is_not_a_card_runs_nothing(card, message):
    """NaN reaches the browser as a literal its JSON.parse refuses, and the UI draws only
    cards it knows: a turn must not wait on a card nobody can answer. The turn fails
    before any of its calls runs, the ungated one before the review included."""
    calculator = _CountingCalculator()
    risky = ToolCall(id="c2", name="risky", arguments={})
    graph = _build([_calls(_calculate("c1"), risky)], calculator, _ReviewReturns("risky", card))
    config = _config()

    failure = await _failed_with(graph, config, "work out 6*7, then take the risk")

    assert failure == message
    assert calculator.runs == 0
    assert [e for e in _drain(config) if e.type == "tool_result"] == []


async def test_an_async_review_is_refused_before_any_call_runs():
    calculator = _CountingCalculator()
    risky = ToolCall(id="c2", name="risky", arguments={})
    graph = _build([_calls(_calculate("c1"), risky)], calculator, _AsyncReview("risky"))
    config = _config()

    failure = await _failed_with(graph, config, "work out 6*7, then take the risk")

    assert failure == _ASYNC_REVIEW
    assert calculator.runs == 0


async def test_an_async_review_leaves_no_coroutine_unawaited():
    graph = _build(
        [_calls(ToolCall(id="c1", name="risky", arguments={}))], _AsyncReview("risky")
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        failure = await _failed_with(graph, _config(), "take the risk")
        gc.collect()

    assert failure == _ASYNC_REVIEW
    assert [str(w.message) for w in caught if "never awaited" in str(w.message)] == []


async def test_a_review_that_returns_none_asks_nothing():
    risky = ToolCall(id="c1", name="risky", arguments={})
    graph = _build([_calls(risky), LLMResponse(text="Done.")], _ReviewReturns("risky", None))

    result = await graph.ainvoke(_turn("take the risk"), _config())

    assert not result.get("__interrupt__")
    assert _tool_results(result)["c1"] == "ran"


# --- An answer applies to the review it was given for -----------------------------


async def test_a_denial_holds_when_tool_registration_changed_between_two_reviews():
    """A restart between two reviews of one turn must not shift answers onto other reviews.

    The turn has two reviews: a memory proposal, then the calculator call. The
    proposal is approved, the process restarts without the memory tools, and the
    second answer is a denial. Nothing may run.
    """
    checkpointer = MemorySaver()
    before = _build(
        [_calls(_remember("c1", "likes tea"), _calculate("c2"))],
        _ApprovableCalculator(), RememberTool(InMemoryLongTerm()), checkpointer=checkpointer,
    )
    after = _build(
        [LLMResponse(text="Understood.")], _ApprovableCalculator(), checkpointer=checkpointer
    )
    config = _config()
    await before.ainvoke(_turn("remember I like tea and work out 6*7"), config)
    await before.ainvoke(_APPROVE, config)

    result = await after.ainvoke(_DENY, config)

    assert _tool_results(result)["c2"] == "Rejected by user."


async def test_an_approval_covers_only_the_review_it_answered_after_a_restart():
    """Approving a memory proposal must not approve a call a restart regrouped with it.

    The turn has two reviews: a memory proposal, then the calculator call. The
    process restarts without the memory tools while the proposal is pending. Worked
    out again from the tools then registered, both calls would share one review,
    and the answer to the proposal would approve it.
    """
    checkpointer = MemorySaver()
    before = _build(
        [_calls(_remember("c1", "likes tea"), _calculate("c2"))],
        _ApprovableCalculator(), RememberTool(InMemoryLongTerm()), checkpointer=checkpointer,
    )
    after = _build([LLMResponse(text="Done.")], _ApprovableCalculator(), checkpointer=checkpointer)
    config = _config()
    await before.ainvoke(_turn("remember I like tea and work out 6*7"), config)

    result = await after.ainvoke(_APPROVE, config)

    assert _pending(result) == [
        {
            "mode": "approval",
            "tool_calls": [
                {"name": "calculator", "args": {"expression": "6*7"}, "call_id": "c2"}
            ],
        }
    ]
    assert "c2" not in _tool_results(result)


@pytest.mark.parametrize(
    ("answer", "told_the_model"),
    [
        pytest.param({"action": "deny"}, "Rejected by user.", id="deny"),
        pytest.param({"action": "feedback", "feedback": "use 7*6"}, "use 7*6", id="feedback"),
    ],
)
async def test_an_answer_is_honoured_when_the_tool_stopped_needing_approval(
    answer, told_the_model
):
    """A restart that changes what needs approval must not drop a pending answer."""
    checkpointer = MemorySaver()
    before = _build(
        [_calls(_calculate("c1"))], _ApprovableCalculator(), checkpointer=checkpointer
    )
    after = _build([LLMResponse(text="Understood.")], CalculatorTool(), checkpointer=checkpointer)
    config = _config()
    await before.ainvoke(_turn("work out 6*7"), config)

    result = await after.ainvoke(Command(resume=answer), config)

    assert told_the_model in _tool_results(result)["c1"]


async def test_an_approval_from_an_abandoned_turn_does_not_cover_a_later_call():
    """Approvals belong to the turn they were given in, even when a call id repeats."""
    memory = InMemoryLongTerm()
    graph = _graph(
        [
            _calls(_remember("c1", "likes tea"), _remember("c2", "lives in Rome")),
            _calls(_remember("c1", "has a cat")),
        ],
        memory, CalculatorTool(),
    )
    config = _config()
    await graph.ainvoke(_turn("remember two things"), config)
    await graph.ainvoke(_APPROVE, config)  # c1 is approved; c2 is still pending

    result = await graph.ainvoke(_turn("never mind, remember I have a cat"), config)

    assert _pending(result) == [
        {"mode": "memory_proposal", "proposed": "has a cat", "call_id": "c1"}
    ]
    assert await _remembered(memory) == {"likes tea"}


async def test_a_thread_saved_without_stored_reviews_is_still_asked():
    """A thread saved before reviews were stored may be waiting on one."""
    memory = InMemoryLongTerm()
    graph = _graph(
        [_calls(_remember("c1", "likes tea")), LLMResponse(text="Not saved.")],
        memory, CalculatorTool(),
    )
    config = _config()
    await graph.ainvoke(_turn("remember I like tea"), config)
    # The thread as such a version left it: the model's calls, and no reviews.
    await graph.aupdate_state(config, {"reviews": None}, as_node="call_model")

    asked = await graph.ainvoke(None, config)
    await graph.ainvoke(_DENY, config)

    assert _pending(asked) == [
        {"mode": "memory_proposal", "proposed": "likes tea", "call_id": "c1"}
    ]
    assert await _remembered(memory) == set()


# --- A thread paused by the version before per-call reviews --------------------------

_OLD_REVIEWS = [
    {"mode": "memory_proposal", "proposed": "likes tea", "call_id": "c1"},
    _approval_card("c2"),
]


async def _paused_as_the_old_version_left_it(approved: int):
    """A turn of two calls (a memory proposal, then a calculator call) whose thread is
    as the version that asked one review after another left it: the reviews it stored,
    each covering the whole turn, and how many of them were approved. No answers."""
    memory = InMemoryLongTerm()
    graph = _graph(
        [_calls(_remember("c1", "likes tea"), _calculate("c2")), LLMResponse(text="Done.")],
        memory, _ApprovableCalculator(),
    )
    config = _config()
    await graph.ainvoke(_turn("remember I like tea and work out 6*7"), config)
    await graph.aupdate_state(
        config,
        {"reviews": _OLD_REVIEWS, "answers": None, "reviews_approved": approved},
        as_node="call_model",
    )
    asked = await graph.ainvoke(None, config)
    return graph, config, memory, asked


async def test_an_old_paused_thread_is_asked_the_card_it_was_paused_on():
    *_, asked = await _paused_as_the_old_version_left_it(approved=1)

    assert _pending(asked) == [_approval_card("c2")]


async def test_an_old_turn_runs_nothing_until_every_one_of_its_cards_is_approved():
    graph, config, memory, asked = await _paused_as_the_old_version_left_it(approved=0)

    after_first_approval = await graph.ainvoke(_APPROVE, config)

    assert _pending(asked) == [_OLD_REVIEWS[0]]
    assert _pending(after_first_approval) == [_OLD_REVIEWS[1]]
    assert "c1" not in _tool_results(after_first_approval)
    assert await _remembered(memory) == set()


async def test_denying_an_old_card_rejects_its_whole_turn():
    graph, config, memory, _ = await _paused_as_the_old_version_left_it(approved=1)

    result = await graph.ainvoke(_DENY, config)

    assert _tool_results(result) == {"c1": "Rejected by user.", "c2": "Rejected by user."}
    assert await _remembered(memory) == set()


async def test_approving_the_last_old_card_runs_its_whole_turn():
    graph, config, memory, _ = await _paused_as_the_old_version_left_it(approved=1)

    result = await graph.ainvoke(_APPROVE, config)

    assert await _remembered(memory) == {"likes tea"}
    assert _tool_results(result)["c2"] == "42"


# --- An answer the gate cannot read is a denial -------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"action": ["approve"]}, id="action-is-a-list"),
        pytest.param({"action": {"approve": True}}, id="action-is-an-object"),
        pytest.param({"approved": "false"}, id="approved-is-the-string-false"),
        pytest.param({"approved": 1}, id="approved-is-a-number"),
        pytest.param({"action": "approve", "approved": False}, id="keys-disagree"),
        pytest.param({"action": "retry", "approved": True}, id="unknown-action"),
        pytest.param({"action": ["approve"], "approved": True}, id="unreadable-action"),
    ],
)
async def test_an_answer_that_is_not_a_clear_approval_is_a_denial(answer):
    memory = InMemoryLongTerm()
    graph = _graph(
        [_calls(_remember("c1", "likes tea")), LLMResponse(text="Not saved.")],
        memory, CalculatorTool(),
    )
    config = _config()
    await graph.ainvoke(_turn("remember I like tea"), config)

    result = await graph.ainvoke(Command(resume=answer), config)

    assert _tool_results(result)["c1"] == "Rejected by user."
    assert await _remembered(memory) == set()


# --- An answer is stored in one form the checkpoint can always save ----------------------


async def _answer_with(graph, config: dict, answer):
    """Answer the card the run waits on, the way POST /resume does: keyed by the
    interrupt's id, so any value (None included) reaches that interrupt."""
    [pending] = (await graph.aget_state(config)).interrupts
    return await graph.ainvoke(Command(resume={pending.id: answer}), config)


async def _after_an_answer(graph, config: dict) -> list[dict]:
    """The state each checkpoint that followed an answered card holds."""
    return [
        snapshot.values
        async for snapshot in graph.aget_state_history(config)
        if snapshot.next == ("execute_tools",) and snapshot.values["answers"]
    ]


async def _stored_answers(graph, config: dict) -> list[list[dict]]:
    return [values["answers"] for values in await _after_an_answer(graph, config)]


async def _channel_versions(graph, config: dict) -> dict:
    """A channel's version moves each time a step writes it, and Postgres stores a list
    channel as a new blob per version."""
    return (await graph.checkpointer.aget_tuple(config)).checkpoint["channel_versions"]


@pytest.mark.parametrize(
    ("sent", "stored"),
    [
        pytest.param({"action": "approve"}, {"action": "approve"}, id="approve"),
        pytest.param({"action": "deny"}, {"action": "deny"}, id="deny"),
        pytest.param({"approved": True}, {"action": "approve"}, id="uis-approved-true"),
        pytest.param({"approved": False}, {"action": "deny"}, id="uis-approved-false"),
        pytest.param(
            {"action": "approve", "approved": True}, {"action": "approve"}, id="both-keys-approve"
        ),
        pytest.param({"action": "approve", "n": 7}, {"action": "approve"}, id="other-keys-dropped"),
        pytest.param(
            {"action": "feedback", "feedback": "use 7*6", "n": 7},
            {"action": "feedback", "feedback": "use 7*6"},
            id="feedback-keeps-its-text-only",
        ),
        pytest.param({"action": "feedback"}, {"action": "deny"}, id="feedback-without-text"),
        pytest.param(
            {"action": "feedback", "feedback": "  "}, {"action": "deny"}, id="feedback-blank"
        ),
        pytest.param(
            {"action": "feedback", "feedback": 7}, {"action": "deny"}, id="feedback-not-text"
        ),
        pytest.param({"action": "retry"}, {"action": "deny"}, id="unknown-action"),
        pytest.param({"action": "approve", "approved": False}, {"action": "deny"}, id="disagree"),
        pytest.param({}, {"action": "deny"}, id="empty"),
        pytest.param(None, {"action": "deny"}, id="none"),
        pytest.param("approve", {"action": "deny"}, id="a-string"),
        pytest.param(["approve"], {"action": "deny"}, id="a-list"),
        pytest.param(True, {"action": "deny"}, id="true"),
        pytest.param(1, {"action": "deny"}, id="a-number"),
    ],
)
async def test_an_answer_is_stored_in_its_canonical_form(sent, stored):
    graph = _graph(
        [_calls(_calculate("c1")), LLMResponse(text="Done.")],
        InMemoryLongTerm(), _ApprovableCalculator(),
    )
    config = _config()
    await graph.ainvoke(_turn("work out 6*7"), config)

    await _answer_with(graph, config, sent)

    assert await _stored_answers(graph, config) == [[stored]]


_SECOND_CARD = [{"mode": "memory_proposal", "proposed": "lives in Rome", "call_id": "c2"}]


async def _resumed_after_a_stored_answer(graph, config: dict, stored: dict) -> dict:
    """A thread paused on its first card, with `stored` saved as that card's answer the
    way an earlier version saved what the client sent, then resumed."""
    await graph.ainvoke(_turn("remember two things"), config)
    await graph.aupdate_state(config, {"answers": [stored]}, as_node="approval_gate")
    return await graph.ainvoke(None, config)


@pytest.mark.parametrize(
    "stored",
    [
        pytest.param({"approved": True}, id="the-uis-approved-true"),
        pytest.param({"action": "approve", "approved": True}, id="both-keys"),
    ],
)
async def test_an_approval_saved_as_sent_by_an_earlier_version_still_runs_its_call(stored):
    memory = InMemoryLongTerm()
    graph = _two_proposals(memory)
    config = _config()

    resumed = await _resumed_after_a_stored_answer(graph, config, stored)

    assert await _remembered(memory) == {"likes tea"}
    assert _pending(resumed) == _SECOND_CARD


@pytest.mark.parametrize(
    ("stored", "told_the_model"),
    [
        pytest.param({"approved": False}, "Rejected by user.", id="the-uis-approved-false"),
        pytest.param(
            {"action": "feedback", "feedback": "only tea", "n": 7},
            "User feedback on remember: only tea. Please revise your approach and try again.",
            id="feedback-with-another-key",
        ),
        pytest.param(
            {"action": "feedback"},
            "User feedback on remember: . Please revise your approach and try again.",
            id="feedback-without-text",
        ),
    ],
)
async def test_a_non_approval_saved_as_sent_by_an_earlier_version_still_decides_its_call(
    stored, told_the_model
):
    memory = InMemoryLongTerm()
    graph = _two_proposals(memory)
    config = _config()

    resumed = await _resumed_after_a_stored_answer(graph, config, stored)

    assert _tool_results(resumed)["c1"] == told_the_model
    assert await _remembered(memory) == set()
    assert _pending(resumed) == _SECOND_CARD


async def test_an_answer_is_stored_without_writing_the_reviews_again():
    """k cards would otherwise store the reviews k + 1 times."""
    graph = _two_proposals(InMemoryLongTerm())
    config = _config()
    await graph.ainvoke(_turn("remember two things"), config)
    before = await _channel_versions(graph, config)

    await graph.ainvoke(_APPROVE, config)

    after = await _channel_versions(graph, config)
    assert after["reviews"] == before["reviews"]
    assert after["answers"] != before["answers"]


async def test_reviews_worked_out_at_the_gate_are_stored_with_the_answer():
    """A thread saved without reviews gets them from the tools registered now, and a
    restart must not change what its next pass asks."""
    graph = _graph(
        [_calls(_remember("c1", "likes tea")), LLMResponse(text="Not saved.")],
        InMemoryLongTerm(), CalculatorTool(),
    )
    config = _config()
    await graph.ainvoke(_turn("remember I like tea"), config)
    await graph.aupdate_state(config, {"reviews": None}, as_node="call_model")
    await graph.ainvoke(None, config)

    await graph.ainvoke(_DENY, config)

    [after_the_answer] = await _after_an_answer(graph, config)
    assert after_the_answer["reviews"] == [
        {
            "calls": [0],
            "review": {"mode": "memory_proposal", "proposed": "likes tea", "call_id": "c1"},
        }
    ]


async def test_an_old_threads_reviews_are_stored_converted_with_the_answer():
    graph, config, _, _ = await _paused_as_the_old_version_left_it(approved=1)

    await graph.ainvoke(_APPROVE, config)

    [after_the_answer] = await _after_an_answer(graph, config)
    assert after_the_answer["reviews"] == [
        {"calls": [0, 1], "review": _OLD_REVIEWS[0]},
        {"calls": [0, 1], "review": _OLD_REVIEWS[1]},
    ]
    assert after_the_answer["answers"] == [{"action": "approve"}, {"action": "approve"}]


# --- What a denial tells the model ----------------------------------------------------


async def test_the_reply_to_a_denial_is_told_the_user_declined_and_nothing_was_done():
    """Told only "Rejected by user.", in a tool result, the model answered a declined
    memory with "I'll remember that", as if it had been saved. A system message
    after the results, telling it to say so, made it reply "I won't store that"."""
    llm = FakeLLMClient(
        [_calls(_remember("c1", "likes tea")), LLMResponse(text="Not saved."),
         LLMResponse(text="Hello.")]
    )
    graph = _build_on(llm, RememberTool(InMemoryLongTerm()))
    config = _config()
    await graph.ainvoke(_turn("remember I like tea"), config)
    await graph.ainvoke(_DENY, config)

    reply_to_the_denial = llm.calls[-1]

    notice = reply_to_the_denial[-1]
    assert notice.role == Role.SYSTEM
    assert "declined" in notice.content
    assert "Tell them it was not done" in notice.content


def _two_proposals_on(llm: FakeLLMClient):
    return _build_on(llm, RememberTool(InMemoryLongTerm()))


def _two_proposals_then(reply: str) -> FakeLLMClient:
    return FakeLLMClient(
        [
            _calls(_remember("c1", "likes tea"), _remember("c2", "lives in Rome")),
            LLMResponse(text=reply),
        ]
    )


async def test_the_reply_to_a_partly_declined_turn_is_told_which_calls_were_declined():
    """With one of two proposals approved, a notice that everything was declined would
    be false, and none lets the model say both were saved."""
    llm = _two_proposals_then("Noted.")
    graph = _two_proposals_on(llm)
    config = _config()
    await graph.ainvoke(_turn("remember two things"), config)
    await graph.ainvoke(_APPROVE, config)
    await graph.ainvoke(_DENY, config)

    notice = llm.calls[-1][-1]

    assert notice.role == Role.SYSTEM
    assert "Rejected by user." in notice.content
    assert "as their results say" in notice.content


async def test_the_notice_of_a_denial_and_feedback_does_not_say_the_other_call_ran():
    """A call given feedback did not run either, so "the others ran" would be false."""
    llm = _two_proposals_then("Noted.")
    graph = _two_proposals_on(llm)
    config = _config()
    await graph.ainvoke(_turn("remember two things"), config)
    await graph.ainvoke(_DENY, config)
    await graph.ainvoke(Command(resume={"action": "feedback", "feedback": "only the tea"}), config)

    notice = llm.calls[-1][-1]

    assert notice.role == Role.SYSTEM
    assert "Rejected by user." in notice.content
    assert "the others ran" not in notice.content


async def test_a_turn_without_a_denial_gets_no_notice():
    llm = _two_proposals_then("Noted.")
    graph = _two_proposals_on(llm)
    config = _config()
    await graph.ainvoke(_turn("remember two things"), config)
    await graph.ainvoke(_APPROVE, config)
    await graph.ainvoke(_APPROVE, config)

    assert llm.calls[-1][-1].role != Role.SYSTEM


async def test_the_notice_of_a_denial_is_sent_once_and_never_stored():
    llm = FakeLLMClient(
        [_calls(_remember("c1", "likes tea")), LLMResponse(text="Not saved."),
         LLMResponse(text="Hello.")]
    )
    graph = _build_on(llm, RememberTool(InMemoryLongTerm()))
    config = _config()
    await graph.ainvoke(_turn("remember I like tea"), config)
    denied = await graph.ainvoke(_DENY, config)
    notice = llm.calls[-1][-1]

    await graph.ainvoke(_turn("hi"), config)

    assert notice.role == Role.SYSTEM
    assert notice not in denied["messages"]
    assert notice not in llm.calls[-1]


# --- What an answer streams to the browser -------------------------------------------


def _drain(config: dict) -> list:
    """Every event the run streamed since the last drain."""
    queue: asyncio.Queue = config["configurable"]["event_queue"]
    events = []
    while not queue.empty():
        events.append(queue.get_nowait())
    return events


def _reply_text(events: list) -> str:
    """What the browser shows as the reply: the text of every text event, joined."""
    return "".join(event.text for event in events if event.type in ("token", "thinking"))


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"action": "deny"}, id="deny"),
        pytest.param({"action": "feedback", "feedback": "only the tea"}, id="feedback"),
    ],
)
async def test_an_answer_streams_what_the_model_was_told_and_then_only_its_reply(answer):
    """Each call's outcome arrives as that call's result, and the reply is the model's
    text alone. A notice streamed as text ran into the reply, and the browser showed
    the reply twice: once behind the notice, once on its own."""
    graph = _graph(
        [_calls(_remember("c1", "likes tea")), LLMResponse(text="Noted.")],
        InMemoryLongTerm(), CalculatorTool(),
    )
    config = _config()
    await graph.ainvoke(_turn("remember I like tea"), config)
    _drain(config)

    result = await graph.ainvoke(Command(resume=answer), config)

    events = _drain(config)
    streamed_results = {e.call_id: e.text for e in events if e.type == "tool_result"}
    assert streamed_results == _tool_results(result)
    assert _reply_text(events) == "Noted."
