"""What POST /resume accepts as an answer, and what a failed save may not let run.

An answer reaches the checkpoint, and its feedback reaches the model. So the answer is
one of the shapes the UI sends, feedback is refused wherever nothing screens it, and a
refusal is a 422 before the run starts: the call stays unrun and its card stays pending.
The graph-level rules are in tests/unit/test_approval_gate_reviews.py.
"""
from __future__ import annotations

import httpx2
import pytest
from langgraph.checkpoint.memory import MemorySaver

import harness.api.main as _main
import harness.orchestration.build as build_module
from harness.adapters.llm.fake import FakeLLMClient
from harness.adapters.tools.calculator import CalculatorTool
from harness.core.tools.base import approval_review
from harness.core.tools.registry import ToolRegistry
from harness.core.types import LLMResponse, ToolCall
from harness.orchestration.loop import build_graph
from harness.security.input_guard import GuardLimits, InputGuard
from tests.integration.conftest import sse_frames, thread_id_from


def _propose_a_memory(client_with_fake, monkeypatch) -> httpx2.AsyncClient:
    """The agent's first reply proposes a memory; its second says it is done."""
    client, _ = client_with_fake
    # In memory, so an approved proposal never reaches the developer's own store.
    monkeypatch.setenv("HARNESS_MEMORY_BACKEND", "in_memory")
    # Tool results with their text, so a test can tell a saved proposal from a rejected one.
    monkeypatch.setenv("HARNESS_SHOW_TOOL_DETAILS", "true")
    proposal = LLMResponse(
        text="", tool_calls=(ToolCall(id="c1", name="remember", arguments={"text": "tea"}),)
    )
    fake = FakeLLMClient([proposal, LLMResponse(text="Done.")])
    monkeypatch.setattr(build_module, "build_llm", lambda settings, parser: fake)
    return client


async def _asked(client: httpx2.AsyncClient) -> tuple[str, str]:
    """Start the chat: the thread's id, and the id of the card it waits on."""
    started = await client.post("/chat/stream", json={"message": "I like tea"})
    [card] = [f["args"] for f in sse_frames(started) if f.get("type") == "interrupt"]
    return thread_id_from(started), card["interrupt_id"]


async def _answer(client: httpx2.AsyncClient, thread_id: str, interrupt_id: str, decision):
    return await client.post(
        f"/resume/{thread_id}", json={"interrupt_id": interrupt_id, "decision": decision}
    )


def _tool_results(response: httpx2.Response) -> list[str]:
    return [f["text"] for f in sse_frames(response) if f.get("type") == "tool_result"]


def _frame_types(response: httpx2.Response) -> list[str]:
    return [frame["type"] for frame in sse_frames(response)[1:]]


# --- The shapes an answer may take -----------------------------------------------------


@pytest.mark.parametrize(
    "decision",
    [
        pytest.param({"action": "maybe"}, id="unknown-action"),
        pytest.param({"action": ["approve"]}, id="action-is-a-list"),
        pytest.param({"approved": "false"}, id="approved-is-the-string-false"),
        pytest.param({"approved": 1}, id="approved-is-a-number"),
        pytest.param({"action": "approve", "approved": True}, id="two-ways-of-answering"),
        pytest.param({}, id="no-answer"),
        pytest.param({"action": "approve", "n": 10**30}, id="an-integer-the-checkpoint-cannot-save"),
        pytest.param({"approved": True, "note": "x"}, id="unknown-key"),
        pytest.param({"action": "feedback"}, id="feedback-without-text"),
        pytest.param({"action": "feedback", "feedback": ""}, id="feedback-empty"),
        pytest.param({"action": "feedback", "feedback": "  "}, id="feedback-blank"),
        pytest.param({"action": "feedback", "feedback": 7}, id="feedback-not-text"),
        pytest.param({"action": "approve", "feedback": "x"}, id="text-with-an-approval"),
        pytest.param({"action": "deny", "feedback": "x"}, id="text-with-a-denial"),
        pytest.param({"approved": True, "feedback": "x"}, id="text-with-the-uis-approval"),
        pytest.param(None, id="null"),
        pytest.param("approve", id="a-string"),
        pytest.param(["approve"], id="a-list"),
        pytest.param(True, id="a-boolean"),
    ],
)
async def test_an_answer_of_another_shape_is_refused(client_with_fake, monkeypatch, decision):
    client = _propose_a_memory(client_with_fake, monkeypatch)
    thread_id, interrupt_id = await _asked(client)

    response = await _answer(client, thread_id, interrupt_id, decision)

    assert response.status_code == 422


async def test_a_refused_answer_leaves_the_call_unrun_and_its_card_pending(
    client_with_fake, monkeypatch
):
    client = _propose_a_memory(client_with_fake, monkeypatch)
    thread_id, interrupt_id = await _asked(client)
    await _answer(client, thread_id, interrupt_id, {"action": "approve", "n": 10**30})

    approved = await _answer(client, thread_id, interrupt_id, {"action": "approve"})

    assert approved.status_code == 200
    [saved] = _tool_results(approved)
    assert saved.startswith("Remembered (id=")
    assert _frame_types(approved)[-1] == "final"


@pytest.mark.parametrize(
    ("decision", "told_the_model"),
    [
        pytest.param({"action": "deny"}, "Rejected by user.", id="deny"),
        pytest.param({"approved": False}, "Rejected by user.", id="the-uis-approved-false"),
        pytest.param(
            {"action": "feedback", "feedback": "only the tea"},
            "User feedback on remember: only the tea. Please revise your approach and try again.",
            id="feedback",
        ),
    ],
)
async def test_an_answer_of_a_shape_the_ui_sends_reaches_its_call(
    client_with_fake, monkeypatch, decision, told_the_model
):
    client = _propose_a_memory(client_with_fake, monkeypatch)
    thread_id, interrupt_id = await _asked(client)

    response = await _answer(client, thread_id, interrupt_id, decision)

    assert response.status_code == 200
    assert _tool_results(response) == [told_the_model]


async def test_the_uis_approved_true_runs_the_call(client_with_fake, monkeypatch):
    client = _propose_a_memory(client_with_fake, monkeypatch)
    thread_id, interrupt_id = await _asked(client)

    response = await _answer(client, thread_id, interrupt_id, {"approved": True})

    [saved] = _tool_results(response)
    assert saved.startswith("Remembered (id=")


# --- Feedback reaches the model, so only where it may ----------------------------------


@pytest.mark.parametrize(
    ("length", "status"),
    [pytest.param(9, 200, id="below"), pytest.param(10, 200, id="at"), pytest.param(11, 422, id="over")],
)
async def test_feedback_longer_than_a_message_may_be_is_refused(
    client_with_fake, monkeypatch, length, status
):
    monkeypatch.setenv("HARNESS_MAX_MESSAGE_CHARS", "10")
    client = _propose_a_memory(client_with_fake, monkeypatch)
    thread_id, interrupt_id = await _asked(client)

    response = await _answer(
        client, thread_id, interrupt_id, {"action": "feedback", "feedback": "x" * length}
    )

    assert response.status_code == status


async def test_feedback_refused_for_its_length_leaves_its_card_answerable(
    client_with_fake, monkeypatch
):
    monkeypatch.setenv("HARNESS_MAX_MESSAGE_CHARS", "10")
    client = _propose_a_memory(client_with_fake, monkeypatch)
    thread_id, interrupt_id = await _asked(client)
    await _answer(
        client, thread_id, interrupt_id, {"action": "feedback", "feedback": "x" * 11}
    )

    denied = await _answer(client, thread_id, interrupt_id, {"action": "deny"})

    assert denied.status_code == 200
    assert _tool_results(denied) == ["Rejected by user."]


async def test_feedback_has_no_length_limit_where_messages_have_none(client_with_fake, monkeypatch):
    monkeypatch.setenv("HARNESS_MAX_MESSAGE_CHARS", "0")
    client = _propose_a_memory(client_with_fake, monkeypatch)
    thread_id, interrupt_id = await _asked(client)

    response = await _answer(
        client, thread_id, interrupt_id, {"action": "feedback", "feedback": "x" * 5000}
    )

    assert response.status_code == 200


@pytest.fixture
def guard_on(monkeypatch):
    """The input guard on, with limits only: no classifier, so nothing calls Azure."""
    monkeypatch.setenv("HARNESS_INPUT_GUARD_ENABLED", "true")
    monkeypatch.setenv("HARNESS_AZURE_ENDPOINT", "https://guard.example.test")
    _main._input_guard = InputGuard(None, GuardLimits(), timeout_seconds=1.0)


async def test_feedback_is_refused_where_the_input_guard_is_on(
    client_with_fake, monkeypatch, guard_on
):
    """It would reach the model without the screening a chat message gets."""
    client = _propose_a_memory(client_with_fake, monkeypatch)
    thread_id, interrupt_id = await _asked(client)

    response = await _answer(
        client, thread_id, interrupt_id, {"action": "feedback", "feedback": "x"}
    )

    assert response.status_code == 422


async def test_feedback_refused_where_the_input_guard_is_on_leaves_its_card_answerable(
    client_with_fake, monkeypatch, guard_on
):
    client = _propose_a_memory(client_with_fake, monkeypatch)
    thread_id, interrupt_id = await _asked(client)
    await _answer(client, thread_id, interrupt_id, {"action": "feedback", "feedback": "x"})

    denied = await _answer(client, thread_id, interrupt_id, {"action": "deny"})

    assert denied.status_code == 200
    assert _tool_results(denied) == ["Rejected by user."]


@pytest.mark.parametrize(
    ("decision", "told_the_model"),
    [
        pytest.param({"action": "deny"}, "Rejected by user.", id="deny"),
        pytest.param({"approved": False}, "Rejected by user.", id="the-uis-approved-false"),
    ],
)
async def test_a_denial_carries_no_text_so_it_works_where_the_input_guard_is_on(
    client_with_fake, monkeypatch, guard_on, decision, told_the_model
):
    client = _propose_a_memory(client_with_fake, monkeypatch)
    thread_id, interrupt_id = await _asked(client)

    response = await _answer(client, thread_id, interrupt_id, decision)

    assert _tool_results(response) == [told_the_model]


async def test_an_approval_works_where_the_input_guard_is_on(client_with_fake, monkeypatch, guard_on):
    client = _propose_a_memory(client_with_fake, monkeypatch)
    thread_id, interrupt_id = await _asked(client)

    response = await _answer(client, thread_id, interrupt_id, {"action": "approve"})

    [saved] = _tool_results(response)
    assert saved.startswith("Remembered (id=")


# --- An answer is saved before its call runs -------------------------------------------


class _SaverThatLosesAnswers(MemorySaver):
    """Saves nothing that holds an answer while its store is `down`, as a database that
    has gone away would."""

    def __init__(self) -> None:
        super().__init__()
        # A dict, because compiling a graph gives it a copy of the saver: the test
        # flips the original, and only shared state reaches the copy.
        self.down = {"now": False}

    async def aput(self, config, checkpoint, metadata, new_versions):
        if self.down["now"] and "answers" in new_versions:
            raise OSError("the checkpoint store is down")
        return await super().aput(config, checkpoint, metadata, new_versions)

    async def aput_writes(self, config, writes, task_id, task_path=""):
        if self.down["now"] and "answers" in [channel for channel, _ in writes]:
            raise OSError("the checkpoint store is down")
        return await super().aput_writes(config, writes, task_id, task_path)


class _CountingApprovableCalculator(CalculatorTool):
    def __init__(self) -> None:
        self.runs = 0

    def review(self, call: ToolCall) -> dict:
        return approval_review(call)

    async def run(self, arguments: dict) -> str:
        self.runs += 1
        return await super().run(arguments)


async def test_an_approval_that_cannot_be_saved_does_not_run_its_call(client_with_fake, monkeypatch):
    """LangGraph saves a step while it starts the next one, so the call it approves would
    run before the save failed, and run again when the same card was answered once more."""
    client, _ = client_with_fake
    saver, calculator = _SaverThatLosesAnswers(), _CountingApprovableCalculator()

    def build_agent(settings, checkpointer):
        llm = FakeLLMClient(
            [
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall(id="c1", name="calculator", arguments={"expression": "6*7"}),
                    ),
                ),
                LLMResponse(text="It is 42."),
            ]
        )
        registry = ToolRegistry()
        registry.register(calculator)
        return build_graph(llm, saver, registry=registry, system_prompt="You are a test agent.")

    monkeypatch.setattr(build_module, "build_agent", build_agent)
    thread_id, interrupt_id = await _asked(client)
    saver.down["now"] = True
    lost = await _answer(client, thread_id, interrupt_id, {"action": "approve"})
    saver.down["now"] = False
    runs_when_the_save_failed = calculator.runs

    retried = await _answer(client, thread_id, interrupt_id, {"action": "approve"})

    assert runs_when_the_save_failed == 0
    assert _frame_types(lost)[-1] == "error"
    assert _frame_types(retried)[-1] == "final"
    assert calculator.runs == 1
