"""A run the store cannot record does not start: its tokens would never count toward the
daily budget, and its visitor could not reopen the thread."""
from __future__ import annotations

import httpx2

import harness.api.main as _main
import harness.orchestration.build as build_module
from harness.adapters.guard.fake import FakeClassifier
from harness.adapters.llm.fake import FakeLLMClient
from harness.core.types import LLMResponse, ToolCall
from harness.security.input_guard import GuardLimits, InputGuard
from harness.security.visitor_text import visitor_text
from tests.integration.conftest import sse_frames, thread_id_from


async def _refuse_run_rows() -> None:
    """Make every INSERT into runs fail, as a missing grant would; reads keep working."""
    store = await _main._get_run_store()
    await store._conn.execute(
        "CREATE TRIGGER refuse_runs BEFORE INSERT ON runs "
        "BEGIN SELECT RAISE(ABORT, 'write refused'); END"
    )
    await store._conn.commit()


async def _accept_run_rows() -> None:
    store = await _main._get_run_store()
    await store._conn.execute("DROP TRIGGER refuse_runs")
    await store._conn.commit()


async def _pause_on_a_card(client: httpx2.AsyncClient, monkeypatch) -> tuple[str, dict]:
    """A thread paused on a proposed memory: its id, and the /resume body approving it."""
    # In memory, so an approved proposal never reaches the developer's own store.
    monkeypatch.setenv("HARNESS_MEMORY_BACKEND", "in_memory")
    proposal = LLMResponse(
        text="",
        tool_calls=(ToolCall(id="c1", name="remember", arguments={"text": "likes tea"}),),
    )
    llm = FakeLLMClient([proposal, LLMResponse(text="Saved.")])
    monkeypatch.setattr(build_module, "build_llm", lambda settings: llm)
    started = await client.post("/chat/stream", json={"message": "remember I like tea"})
    [card] = [f["args"] for f in sse_frames(started) if f.get("type") == "interrupt"]
    approval = {"interrupt_id": card["interrupt_id"], "decision": {"action": "approve"}}
    return thread_id_from(started), approval


async def test_a_message_whose_run_cannot_be_recorded_is_refused(client_with_fake):
    client, _ = client_with_fake
    await _refuse_run_rows()

    response = await client.post("/chat/stream", json={"message": "hi"})

    assert sse_frames(response) == [{
        "type": "final", "text": visitor_text("unavailable"), "name": "", "args": {},
        "call_id": "", "is_error": False, "stopped_reason": "blocked",
    }]


async def test_a_message_whose_run_cannot_be_recorded_never_reaches_the_model(client_with_fake):
    client, llm = client_with_fake
    await _refuse_run_rows()

    await client.post("/chat/stream", json={"message": "hi"})

    assert llm.calls == []


async def test_an_italian_message_whose_run_cannot_be_recorded_is_refused_in_italian(
    client_with_fake,
):
    client, _ = client_with_fake
    _main._input_guard = InputGuard(
        FakeClassifier({"language_it": 0.99}), GuardLimits(), timeout_seconds=1.0
    )
    await _refuse_run_rows()

    response = await client.post("/chat/stream", json={"message": "ciao"})

    assert sse_frames(response)[0].get("text") == visitor_text("unavailable", "it")


async def test_a_resume_whose_run_cannot_be_recorded_is_503(client_with_fake, monkeypatch):
    client, _ = client_with_fake
    thread_id, approval = await _pause_on_a_card(client, monkeypatch)
    await _refuse_run_rows()

    response = await client.post(f"/resume/{thread_id}", json=approval)

    assert response.status_code == 503
    assert response.json() == {"detail": "unavailable, try again"}


async def test_a_refused_resume_leaves_its_card_pending(client_with_fake, monkeypatch):
    client, _ = client_with_fake
    thread_id, approval = await _pause_on_a_card(client, monkeypatch)
    await _refuse_run_rows()
    await client.post(f"/resume/{thread_id}", json=approval)
    await _accept_run_rows()

    retried = await client.post(f"/resume/{thread_id}", json=approval)

    assert retried.status_code == 200
    assert sse_frames(retried)[-1]["type"] == "final"
