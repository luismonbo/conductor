"""Integration test fixtures — clear module-level app state between tests."""
from __future__ import annotations

import asyncio
import json

import httpx2
import pytest

import harness.api.main as _main
import harness.orchestration.build as build_module
from harness.adapters.llm.fake import FakeLLMClient
from harness.api.rate_limit import limiter
from harness.core.types import LLMResponse

_TEST_API_KEY = "test-api-key"


@pytest.fixture(autouse=True)
async def clean_app_state(monkeypatch):
    """Reset all module-level state and force memory checkpointer before each test."""
    monkeypatch.setenv("HARNESS_CHECKPOINTER", "memory")
    monkeypatch.setenv("HARNESS_API_KEY", _TEST_API_KEY)
    monkeypatch.setenv("HARNESS_MEMORY_TOOLS_ENABLED", "true")
    limiter.reset()
    _main._running.clear()
    _main._runtime = None
    _main._runtime_lock = None
    _main._input_guard = None
    yield
    for _sid, task in list(_main._running.values()):
        if task is not None and not task.done():
            task.cancel()
    _main._running.clear()
    # Every checkpointer mode opens storage (memory mode's run store is an
    # in-process sqlite database), so a built runtime always has connections to close.
    if _main._runtime is not None:
        await _main._runtime.aclose()
    _main._runtime = None
    _main._runtime_lock = None
    _main._input_guard = None


@pytest.fixture
async def client_with_fake(monkeypatch, tmp_path):
    """App over ASGI with a scripted FakeLLMClient and tmp sqlite storage.

    Overrides clean_app_state's memory checkpointer: the sqlite checkpointer
    and the run store share the tmp file, so /threads has data to serve.
    """
    monkeypatch.setenv("HARNESS_LLM_BACKEND", "fake")
    monkeypatch.setenv("HARNESS_CHECKPOINTER", "sqlite")
    monkeypatch.setenv("HARNESS_CHECKPOINTER_URL", str(tmp_path / "h.sqlite"))

    fake = FakeLLMClient([LLMResponse(text="Hello from fake!")])
    monkeypatch.setattr(build_module, "build_llm", lambda settings, parser: fake)

    transport = httpx2.ASGITransport(app=_main.app)
    async with httpx2.AsyncClient(
        transport=transport,
        base_url="https://test",
        headers={"Authorization": f"Bearer {_TEST_API_KEY}"},
    ) as client:
        yield client, fake


@pytest.fixture
async def client_with_fake_azure_backend(monkeypatch, tmp_path):
    """Same seam as client_with_fake, but HARNESS_LLM_BACKEND=azure — for
    testing that direct-credentialed backends ignore a client-supplied model
    override, without touching real Azure (build_llm is still faked)."""
    monkeypatch.setenv("HARNESS_LLM_BACKEND", "azure")
    monkeypatch.setenv("HARNESS_CHECKPOINTER", "sqlite")
    monkeypatch.setenv("HARNESS_CHECKPOINTER_URL", str(tmp_path / "h.sqlite"))

    fake = FakeLLMClient([LLMResponse(text="Hello from fake!")])
    monkeypatch.setattr(build_module, "build_llm", lambda settings, parser: fake)

    transport = httpx2.ASGITransport(app=_main.app)
    async with httpx2.AsyncClient(
        transport=transport,
        base_url="https://test",
        headers={"Authorization": f"Bearer {_TEST_API_KEY}"},
    ) as client:
        yield client, fake


def sse_frames(resp: httpx2.Response) -> list[dict]:
    """All `data:` frames of a fully-buffered SSE response, parsed."""
    return [
        json.loads(line[len("data: "):])
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]


def thread_id_from(resp: httpx2.Response) -> str:
    return sse_frames(resp)[0]["thread_id"]


class HeldLLM(FakeLLMClient):
    """Says "hi", but every call first waits until `release` is set: a run that is
    still in flight for as long as a test needs it to be."""

    def __init__(self) -> None:
        super().__init__([LLMResponse(text="hi")], repeat_last=True)
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def stream(self, messages, tools=None, model=None):
        self.started.set()
        await self.release.wait()
        async for chunk in super().stream(messages, tools=tools, model=model):
            yield chunk
