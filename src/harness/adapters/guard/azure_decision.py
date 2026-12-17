"""Microsoft-Decision adapter for the input guard's GuardClassifier port.

One request per message to the Foundry resource's decision endpoint
(POST {endpoint}/providers/microsoft/v1/systemone): every question (the checks
and the language questions) becomes a `noul` question whose true/false criteria
carry its definition and examples as text, the shape Microsoft documents. `deployment` is the Foundry
deployment name, not the model name. The response names the model
(`microsoft-decision-1.1`) but not its version, so the version is pinned on the
deployment: thresholds are calibrated against one version, and a deployment
that auto-upgrades can move underneath them.

Auth is exactly one of the resource's api key (local development) or a bearer
token provider (the Container App's managed identity), as in the LLM adapter.

Every failure is re-raised as GuardClassifierError so the policy never sees a
vendor type. Its message and `cause` carry the HTTP status and the service's
error code (only when that is a plain identifier), never the service's free
text or the request: either can hold the visitor's message, and `cause` reaches
the logs and the guard_decisions table.

A question the reply does not answer, or answers without a probability in
[0, 1], is left out of the result and logged once per reply (its id and why,
never the answer); the call fails only when nothing usable came back. What a
left-out question means is the guard's decision (security/input_guard.py).
"""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx

from harness.core.guard import (
    ClassifierResult,
    Criterion,
    GuardClassifierError,
    GuardQuestion,
)

_PATH = "/providers/microsoft/v1/systemone"
_ATTEMPTS = 2  # the call and one retry; InputGuard's own timeout caps the total
_ERROR_CODE = re.compile(r"[A-Za-z0-9_.\-]{1,60}")  # "DeploymentNotFound", "401"

logger = logging.getLogger(__name__)


class AzureDecisionClassifier:
    def __init__(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        deployment: str,
        *,
        api_key: str | None = None,
        token_provider: Callable[[], str] | None = None,
    ) -> None:
        if bool(api_key) == (token_provider is not None):
            raise ValueError("pass exactly one of api_key and token_provider")
        self._client = client
        self._url = endpoint.rstrip("/") + _PATH
        self._deployment = deployment
        self._api_key = api_key or ""
        self._token_provider = token_provider

    async def classify(
        self, state: Mapping[str, str], questions: Sequence[GuardQuestion]
    ) -> ClassifierResult:
        body = {
            "model": self._deployment,
            "state": dict(state),
            "questions": {question.id: _question(question) for question in questions},
        }
        response = await self._post(body)
        if not response.is_success:
            raise _status_error(response)

        payload = _json_object(response)
        answers = payload.get("answers")
        if not isinstance(answers, dict):
            raise _invalid("the response has no answers object")
        probabilities, left_out = _usable_answers(answers, questions)
        if left_out:
            listed = ", ".join(f"{question_id} ({cause})" for question_id, cause in left_out.items())
            if not probabilities:
                raise GuardClassifierError(
                    f"no usable answer: {listed}",
                    cause=next(iter(left_out.values())),
                    misconfigured=True,
                )
            logger.warning("decision classifier: left out %s", listed)
        return ClassifierResult(
            probabilities=probabilities,
            model=_text(payload.get("model")) or self._deployment,
            request_id=response.headers.get("x-request-id"),
            input_tokens=_input_tokens(payload),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post(self, body: dict[str, Any]) -> httpx.Response:
        headers = await self._auth_headers()
        attempts_left = _ATTEMPTS
        while True:
            attempts_left -= 1
            try:
                response = await self._client.post(self._url, json=body, headers=headers)
            except httpx.TransportError as exc:  # connect, timeout, read, protocol
                if not attempts_left:
                    raise _call_error(exc) from exc
                continue
            except (httpx.RequestError, UnicodeError) as exc:
                # An undecodable reply, or a message JSON cannot encode (a lone
                # surrogate): a retry would fail the same way.
                raise _call_error(exc) from exc
            if attempts_left and _is_retried(response.status_code):
                continue
            return response

    async def _auth_headers(self) -> dict[str, str]:
        if self._token_provider is None:
            return {"api-key": self._api_key}
        try:
            # The provider is sync (azure-identity) and refreshes over the network.
            token = await asyncio.to_thread(self._token_provider)
        except Exception as exc:
            # Misconfigured whatever the cause, so it logs at ERROR: no token means
            # the guard is off for every message, and azure-identity does not say
            # which failures pass on their own.
            raise GuardClassifierError(
                f"{type(exc).__name__} getting an Entra token for the decision endpoint",
                cause=type(exc).__name__, misconfigured=True,
            ) from exc
        return {"Authorization": f"Bearer {token}"}


def _question(question: GuardQuestion) -> dict[str, Any]:
    return {
        "type": "noul",
        "instructions": question.question,
        "criteria": {"true": _criterion(question.yes), "false": _criterion(question.no)},
    }


def _criterion(criterion: Criterion) -> str:
    if not criterion.examples:
        return criterion.definition
    examples = "\n".join(f"- {example}" for example in criterion.examples)
    return f"{criterion.definition}\nExamples:\n{examples}"


def _is_retried(status: int) -> bool:
    return status == 408 or status >= 500


def _is_transient(status: int) -> bool:
    """True for failures that clear up on their own.

    Everything else (a rejected credential or role, a retired or misspelled
    deployment, a request that no longer fits the API) recurs on every call
    until someone fixes it.
    """
    return status in (408, 429) or status >= 500


def _call_error(exc: Exception) -> GuardClassifierError:
    name = type(exc).__name__
    return GuardClassifierError(
        f"{name} calling the decision endpoint", cause=name, misconfigured=False
    )


def _status_error(response: httpx.Response) -> GuardClassifierError:
    status = response.status_code
    code = _error_code(response)
    label = f"HTTP{status}" + (f" {code}" if code else "")
    return GuardClassifierError(
        label, cause=label, misconfigured=not _is_transient(status)
    )


def _error_code(response: httpx.Response) -> str:
    """The service's error code, or "" when it is missing or not a plain identifier."""
    try:
        code = response.json()["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return ""
    return code if isinstance(code, str) and _ERROR_CODE.fullmatch(code) else ""


def _json_object(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise _invalid("the response is not JSON") from exc
    if not isinstance(payload, dict):
        raise _invalid("the response is not a JSON object")
    return payload


def _usable_answers(
    answers: Mapping[str, Any], questions: Sequence[GuardQuestion]
) -> tuple[dict[str, float], dict[str, str]]:
    """Each asked question's P(yes), and the ones left out with why, in question order."""
    probabilities: dict[str, float] = {}
    left_out: dict[str, str] = {}
    for question in questions:
        if question.id not in answers:
            left_out[question.id] = "MissingAnswer"
            continue
        probability = _probability(answers[question.id])
        if probability is None:
            left_out[question.id] = "InvalidResponse"
        else:
            probabilities[question.id] = probability
    return probabilities, left_out


def _probability(answer: Any) -> float | None:
    """The answer's P(yes), or None when it carries none in [0, 1]."""
    value = answer.get("noul") if isinstance(answer, dict) else None
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0.0 <= value <= 1.0:
        return None
    return float(value)


def _input_tokens(payload: Mapping[str, Any]) -> int:
    usage = payload.get("usage")
    tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
    return tokens if isinstance(tokens, int) and not isinstance(tokens, bool) else 0


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _invalid(reason: str) -> GuardClassifierError:
    return GuardClassifierError(reason, cause="InvalidResponse", misconfigured=True)
