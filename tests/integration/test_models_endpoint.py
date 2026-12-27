"""GET /models: the fake backend has no picker; openai_compatible lists the proxy's models; helper sorts SDK pages."""
from types import SimpleNamespace

import httpx
import httpx2
import openai
import pytest
from fastapi.testclient import TestClient

from harness.api.main import app, _list_model_ids
from harness.config.settings import get_settings


def test_models_empty_on_fake_backend(monkeypatch):
    # default must be None too, not just models=[] — a non-null default is a
    # profile name the frontend will send back as a live per-call override
    # (ChatRequest.model -> model_override), and direct backends (fake, azure)
    # have no concept of named profiles. HARNESS_DEFAULT_MODEL is set here to
    # prove the backend itself suppresses it, not merely that the var is unset.
    monkeypatch.setenv("HARNESS_LLM_BACKEND", "fake")
    monkeypatch.setenv("HARNESS_DEFAULT_MODEL", "local-gemma")
    with TestClient(app, headers={"Authorization": f"Bearer {get_settings().api_key}"}) as client:
        resp = client.get("/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body == {"models": [], "default": None}


async def test_list_model_ids_sorts():
    class _Models:
        async def list(self):
            return SimpleNamespace(
                data=[SimpleNamespace(id="gpt"), SimpleNamespace(id="claude")]
            )

    stub = SimpleNamespace(models=_Models())
    assert await _list_model_ids(stub) == ["claude", "gpt"]


# ---------------------------------------------------------------------------
# openai_compatible: the proxy's own model list
# ---------------------------------------------------------------------------


class _Proxy:
    """The LiteLLM proxy as httpx.MockTransport: serves `models`, or is down."""

    def __init__(self) -> None:
        self.models: list[str] = []
        self.down = False
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.down:
            raise httpx.ConnectError("proxy is down", request=request)
        return httpx.Response(200, json={
            "object": "list",
            "data": [
                {"id": name, "object": "model", "created": 0, "owned_by": "proxy"}
                for name in self.models
            ],
        })


@pytest.fixture
def proxy(monkeypatch) -> _Proxy:
    """Route the SDK client /models builds to the fake proxy, keeping the real constructor."""
    fake = _Proxy()
    real_client = openai.AsyncOpenAI

    class _Client(real_client):
        def __init__(self, **kwargs) -> None:
            super().__init__(
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(fake.handle)),
                max_retries=0,
                **kwargs,
            )

    monkeypatch.setattr(openai, "AsyncOpenAI", _Client)
    monkeypatch.setenv("HARNESS_LLM_BACKEND", "openai_compatible")
    monkeypatch.setenv("HARNESS_LLM_BASE_URL", "http://proxy.test:4000/v1")
    return fake


@pytest.fixture
async def models_client():
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(
        transport=transport,
        base_url="https://test",
        headers={"Authorization": f"Bearer {get_settings().api_key}"},
    ) as client:
        yield client


async def test_models_lists_the_proxys_models_sorted_with_the_default(
    proxy, models_client, monkeypatch
):
    proxy.models = ["gpt", "claude"]
    monkeypatch.setenv("HARNESS_DEFAULT_MODEL", "local-gemma")

    resp = await models_client.get("/models")

    assert resp.status_code == 200
    assert resp.json() == {"models": ["claude", "gpt"], "default": "local-gemma"}


async def test_models_default_is_the_llm_model_when_no_default_is_set(
    proxy, models_client, monkeypatch
):
    proxy.models = ["gemma"]
    monkeypatch.setenv("HARNESS_DEFAULT_MODEL", "")
    monkeypatch.setenv("HARNESS_LLM_MODEL", "gemma")

    resp = await models_client.get("/models")

    assert resp.json() == {"models": ["gemma"], "default": "gemma"}


async def test_models_asks_the_proxy_at_its_base_url(proxy, models_client):
    await models_client.get("/models")

    [request] = proxy.requests
    assert str(request.url) == "http://proxy.test:4000/v1/models"


@pytest.mark.parametrize(
    ("llm_api_key", "sent"),
    [("", "Bearer sk-no-key-required"), ("sk-proxy-key", "Bearer sk-proxy-key")],
)
async def test_models_asks_the_proxy_with_the_configured_key_or_a_placeholder(
    proxy, models_client, monkeypatch, llm_api_key, sent
):
    monkeypatch.setenv("HARNESS_LLM_API_KEY", llm_api_key)

    await models_client.get("/models")

    [request] = proxy.requests
    assert request.headers["authorization"] == sent


async def test_models_is_empty_with_the_default_kept_when_the_proxy_is_down(
    proxy, models_client, monkeypatch
):
    proxy.down = True
    monkeypatch.setenv("HARNESS_DEFAULT_MODEL", "local-gemma")

    resp = await models_client.get("/models")

    assert resp.status_code == 200
    assert resp.json() == {"models": [], "default": "local-gemma"}
