"""A visitor who closes the stream while their reply is still running (a closed tab,
a lost connection).

httpx2's ASGITransport reports `http.disconnect` only after a response has
completed, so these tests call the app the way a server does: one request, then a
hang-up while its response is still streaming.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

import harness.api.main as _main
import harness.orchestration.build as build_module
from harness.observability.run_store.sqlite import SqliteRunStore
from tests.integration.conftest import _TEST_API_KEY, HeldLLM

_SID = "visitor-1"
_TIMEOUT = 5


class _Visitor:
    """One POST /chat/stream sent straight to the app, which can hang up mid-response."""

    def __init__(self, message: str) -> None:
        body = json.dumps({"message": message}).encode()
        self._request = {"type": "http.request", "body": body, "more_body": False}
        self._request_sent = False
        self._hung_up = asyncio.Event()
        self._frames: asyncio.Queue[dict] = asyncio.Queue()
        scope = {
            "type": "http",
            # What uvicorn serves HTTP with: Starlette then watches for the disconnect.
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "https",
            "path": "/chat/stream",
            "raw_path": b"/chat/stream",
            "query_string": b"",
            "root_path": "",
            "headers": [
                (b"host", b"test"),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"authorization", f"Bearer {_TEST_API_KEY}".encode()),
                (b"cookie", f"sid={_SID}".encode()),
            ],
            "client": ("127.0.0.1", 50000),
            "server": ("test", 443),
        }
        self._call = asyncio.create_task(_main.app(scope, self._receive, self._send))

    async def _receive(self) -> dict:
        if not self._request_sent:
            self._request_sent = True
            return self._request
        await self._hung_up.wait()
        return {"type": "http.disconnect"}

    async def _send(self, message: dict) -> None:
        if message["type"] != "http.response.body":
            return
        for line in message["body"].decode().splitlines():
            if line.startswith("data: "):
                self._frames.put_nowait(json.loads(line[len("data: "):]))

    async def next_frame(self) -> dict:
        return await asyncio.wait_for(self._frames.get(), _TIMEOUT)

    async def frames_until(self, frame_type: str) -> list[dict]:
        frames = [await self.next_frame()]
        while frames[-1].get("type") != frame_type:
            frames.append(await self.next_frame())
        return frames

    async def hang_up(self) -> None:
        """Close the connection, and wait for the app to finish with the request."""
        self._hung_up.set()
        await asyncio.wait_for(self._call, _TIMEOUT)


async def _ended(run: asyncio.Task) -> None:
    """Wait for the run's task to end, cancelled or not."""
    await asyncio.wait_for(asyncio.gather(run, return_exceptions=True), _TIMEOUT)


async def _run_rows() -> list[tuple]:
    """(stopped_reason, finished) of every run row."""
    store = await _main._get_run_store()
    cursor = await store._conn.execute(
        "SELECT stopped_reason, finished_at IS NOT NULL FROM runs"
    )
    return [tuple(row) for row in await cursor.fetchall()]


@pytest.fixture
async def hung_up_mid_reply(client_with_fake, monkeypatch):
    """A run still waiting for its model when its visitor closes the stream."""
    client, _ = client_with_fake
    llm = HeldLLM()
    monkeypatch.setattr(build_module, "build_llm", lambda settings, parser: llm)
    visitor = _Visitor("hello")
    thread_id = (await visitor.next_frame())["thread_id"]
    await asyncio.wait_for(llm.started.wait(), _TIMEOUT)
    _sid, run = _main._running[thread_id]

    await visitor.hang_up()
    await _ended(run)

    return SimpleNamespace(client=client, llm=llm, thread_id=thread_id, run=run)


async def test_a_visitor_who_hangs_up_mid_reply_has_the_run_cancelled(hung_up_mid_reply):
    assert hung_up_mid_reply.run.cancelled()
    assert await _run_rows() == [("cancelled", 1)]


async def test_a_thread_whose_visitor_hung_up_takes_the_next_message(hung_up_mid_reply):
    hung_up_mid_reply.llm.release.set()

    resp = await hung_up_mid_reply.client.post(
        "/chat/stream",
        json={"message": "again", "thread_id": hung_up_mid_reply.thread_id},
        headers={"Cookie": f"sid={_SID}"},
    )

    assert resp.status_code == 200


async def test_a_hang_up_while_the_run_is_being_recorded_still_records_it(
    client_with_fake, monkeypatch
):
    llm = HeldLLM()
    monkeypatch.setattr(build_module, "build_llm", lambda settings, parser: llm)
    recording = asyncio.Event()
    may_land = asyncio.Event()
    landed = asyncio.Event()
    finish_run = SqliteRunStore.finish_run

    async def finish_run_once_allowed(self, *args, **kwargs):
        recording.set()
        await may_land.wait()
        await finish_run(self, *args, **kwargs)
        landed.set()

    monkeypatch.setattr(SqliteRunStore, "finish_run", finish_run_once_allowed)
    visitor = _Visitor("hello")
    thread_id = (await visitor.next_frame())["thread_id"]
    await asyncio.wait_for(llm.started.wait(), _TIMEOUT)
    _sid, run = _main._running[thread_id]
    llm.release.set()
    await asyncio.wait_for(recording.wait(), _TIMEOUT)
    await visitor.frames_until("final")

    await visitor.hang_up()
    may_land.set()
    await asyncio.wait_for(landed.wait(), _TIMEOUT)
    await _ended(run)

    assert await _run_rows() == [("final_answer", 1)]
    assert not run.cancelled()
