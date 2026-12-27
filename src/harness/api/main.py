"""FastAPI entry point.

POST /chat/stream  — LangGraph streaming endpoint; emits SSE AgentEvents.
POST /resume/{thread_id} — resume a paused (interrupted) graph run.
POST /cancel/{thread_id} — cancel a running streaming task.
GET  /health       — liveness check.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import uuid
from collections.abc import Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response
from langgraph.types import Command, Durability
from slowapi.errors import RateLimitExceeded

from harness.api.auth import require_api_key
from harness.api.rate_limit import default_limit, limiter, strict_limit
from harness.api.session import attach as attach_session_cookie, read_or_mint
from harness.api.schemas import ChatRequest, ResumeDecision, ResumeRequest
from harness.config.settings import Settings, get_settings
from harness.core.llm.errors import ContentFiltered
from harness.core.types import AgentEvent, Message, Role
from harness.observability.logging_setup import configure_logging
from harness.observability.run_store import RunStore
from harness.observability.token_accumulator import TokenAccumulator
from harness.orchestration.build import AgentRuntime, build_input_guard, build_runtime
from harness.security import egress
from harness.security.input_guard import GuardContext, InputGuard
from harness.security.visitor_text import (
    VisitorLanguage,
    configured_language,
    visitor_text,
)

# Settings() reads HARNESS_-prefixed vars straight from .env itself, but
# get_settings() reads HARNESS_TARGET through os.environ, which needs the file
# loaded into the real process environment first — Docker's env_file: only does
# this for the containerized api service, not `make api`.
# override=False: a real shell export always wins over .env.
load_dotenv(override=False)

# Lazy-initialized module-level state
_runtime: AgentRuntime | None = None
_runtime_lock: asyncio.Lock | None = None
_input_guard: InputGuard | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _runtime, _input_guard
    try:
        # Logging first, so everything startup logs below goes through it.
        configure_logging(get_settings().log_level)
        # Build the entry agent at boot (settings, definition, storage, tools,
        # graph): a missing agent folder or an unavailable required backend stops
        # startup, and /health only answers once the agent can serve.
        await _get_runtime()
        # Build the guard now too, so a guard that cannot be built fails the boot
        # instead of the first visitor's request.
        _get_input_guard()
        yield
    finally:
        # Also after a failed startup: open storage connections (aiosqlite's
        # worker thread is not a daemon) would keep the process from exiting.
        if _input_guard is not None:
            await _input_guard.aclose()
            _input_guard = None
        if _runtime is not None:
            await _runtime.aclose()
            _runtime = None


app = FastAPI(title="Agent Harness", lifespan=lifespan)


@app.middleware("http")
async def _visitor_session(
    request: Request, call_next: RequestResponseEndpoint
) -> Response:
    """Attach an opaque visitor id to every request; issue the cookie once.

    Middleware, not a dependency: FastAPI drops a dependency-set Set-Cookie
    header when the endpoint returns a Response directly (see session.py).
    """
    sid, minted = read_or_mint(request)
    request.state.sid = sid
    response = await call_next(request)
    if minted:
        settings = get_settings()
        attach_session_cookie(
            response,
            sid,
            secure=settings.session_cookie_secure,
            persistent=settings.session_cookie_persistent,
        )
    return response


app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def _rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """429 body reshaped to this API's {"detail": ...} convention (matching the
    404 on GET /threads/{id} and other existing error responses), rather than
    slowapi's own default body shape.

    Retry-After is hardcoded to 60s: both configured tiers (rate_limit_strict,
    rate_limit_default) are per-minute by design. Revisit if a
    non-minute granularity is ever introduced.

    Logs that a limit tripped, with the route and the limit but never the limiter
    key (the visitor's IP): slowapi's own line, which names it, is silenced in
    configure_logging. The route is its template, so a thread id isn't logged.
    """
    route = request.scope.get("route")
    logging.getLogger(__name__).warning(
        "rate limit exceeded route=%s limit=%s",
        getattr(route, "path", request.url.path),
        exc.detail,
    )
    return JSONResponse(
        status_code=429,
        content={"detail": "Rate limit exceeded. Please slow down and try again shortly."},
        headers={"Retry-After": "60"},
    )


# thread_id -> (session_id of the visitor whose run holds the thread, that run's
# task, or None while the run is being set up). See _claim_thread.
_running: dict[str, tuple[str, asyncio.Task | None]] = {}

# Backends where a client-supplied ChatRequest.model is safe to honor:
# openai_compatible routes per-model through a proxy by design; fake never
# calls anything real. A direct-credentialed backend (azure) has one fixed
# real deployment configured -- honoring an arbitrary override would
# silently redirect requests to a different deployment under the same
# credentials. Allowlist, not denylist, so a future direct-credentialed
# backend is safe (ignored) by default rather than needing to remember to
# add it here.
_MODEL_OVERRIDE_SAFE_BACKENDS = {"openai_compatible", "fake"}

async def _get_run_store() -> RunStore:
    """The entry agent's run store, opened with its checkpointer at startup.

    Every checkpointer mode has one, because thread ownership is checked against
    it: memory mode keeps it in an in-process sqlite database that lives as long
    as the runtime.
    """
    return (await _get_runtime()).storage.run_store


def _get_runtime_lock() -> asyncio.Lock:
    global _runtime_lock
    if _runtime_lock is None:
        _runtime_lock = asyncio.Lock()
    return _runtime_lock


async def _get_runtime() -> AgentRuntime:
    """The entry agent's runtime, built once: at startup by lifespan, or by the
    first request when no lifespan ran (tests). The lock makes concurrent first
    callers share one build instead of each opening storage."""
    global _runtime
    if _runtime is not None:
        return _runtime
    async with _get_runtime_lock():
        if _runtime is None:
            _runtime = await build_runtime(get_settings())
    return _runtime


def _get_input_guard() -> InputGuard:
    """The process-wide input guard, built on first use (and at boot by lifespan)."""
    global _input_guard
    if _input_guard is None:
        _input_guard = build_input_guard(get_settings())
    return _input_guard


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict:
    # Unauthenticated and public, so it names nothing about the deployment (SL-3).
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Model listing
# ---------------------------------------------------------------------------

async def _list_model_ids(client: Any) -> list[str]:
    page = await client.models.list()
    return sorted(m.id for m in page.data)


@app.get("/models")
@limiter.limit(default_limit)
async def list_models(request: Request, _auth: None = Depends(require_api_key)) -> dict:
    """Model profiles the proxy serves; the UI picker feeds from this.

    default=None (not settings.default_model/llm_model) whenever there's no
    real picker: the frontend sends `default` straight back as a live
    per-call model override (ChatRequest.model -> model_override), and a
    direct backend (fake, azure) has no named profiles for that override to
    mean anything — it would silently replace the real deployment/model
    (e.g. an Azure deployment name) with whatever local-dev value happens to
    sit in HARNESS_DEFAULT_MODEL/HARNESS_LLM_MODEL.
    """
    settings = get_settings()
    if settings.llm_backend != "openai_compatible":
        return {"models": [], "default": None}
    default = settings.default_model or settings.llm_model
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key or "sk-no-key-required",
    )
    try:
        return {"models": await _list_model_ids(client), "default": default}
    except Exception:
        # Proxy down is not an API error: the picker just hides.
        return {"models": [], "default": default}


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------

async def _thread_state_messages(graph: Any, thread_id: str) -> list[Message] | None:
    snapshot = await graph.aget_state(
        {"configurable": {"thread_id": thread_id}}
    )
    if not snapshot or not snapshot.values:
        return None
    return snapshot.values.get("messages") or None


def _title_from(messages: list[Message]) -> str:
    first_user = next((m for m in messages if m.role == Role.USER), None)
    return (first_user.content[:60] if first_user else "")


def _is_issued_thread_id(thread_id: str) -> bool:
    """True for the text this API issues thread ids in: a uuid4, hyphenated, lower case.

    The id comes from a visitor (the JSON body or the URL path). Anything else cannot
    be a thread of ours, and must not reach the run store: Postgres rejects NUL in
    text, and the store logs its error with the id as typed, newlines and all.
    uuid.UUID() alone also accepts braces, "urn:uuid:", capitals, hyphens anywhere
    and whitespace around the digits, so the text must round-trip.
    """
    try:
        return str(uuid.UUID(thread_id)) == thread_id
    except ValueError:
        return False


async def _require_owned_thread(request: Request, thread_id: str) -> None:
    """404 unless this visitor's session owns thread_id.

    Enforced identically in every checkpointer mode: there is always a run
    store to check against (see _get_run_store). 404 rather than 403, so a
    thread that is not yours is indistinguishable from one that does not exist,
    and so is an id the server never issued (answered without asking the store).
    """
    if not _is_issued_thread_id(thread_id):
        raise HTTPException(status_code=404, detail="unknown thread")
    run_store = await _get_run_store()
    if not await run_store.owns_thread(request.state.sid, thread_id):
        raise HTTPException(status_code=404, detail="unknown thread")


async def _last_assistant_text(graph: Any, thread_id: str) -> str | None:
    """The most recent assistant message with text; tool-call-only turns are skipped."""
    messages = await _thread_state_messages(graph, thread_id) or []
    return next(
        (m.content for m in reversed(messages) if m.role == Role.ASSISTANT and m.content),
        None,
    )


def _utc_midnight() -> datetime:
    """Start of the current UTC day: the daily token budget counts from here."""
    now = datetime.now(timezone.utc)
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


async def _guard_context(
    guard: InputGuard,
    req: ChatRequest,
    runtime: AgentRuntime,
    run_store: RunStore,
) -> GuardContext:
    """Gather what the guard needs, querying only for the checks that are on."""
    limits = guard.limits
    previous_reply = (
        await _last_assistant_text(runtime.graph, req.thread_id)
        if req.thread_id and guard.classifier_enabled
        else None
    )
    tokens_today = (
        await run_store.tokens_since(_utc_midnight())
        if limits.daily_token_budget
        else 0
    )
    return GuardContext(
        message=req.message,
        system_prompt=runtime.definition.prompt,
        previous_reply=previous_reply,
        tokens_today=tokens_today,
    )


def _blocked_response(refusal: str) -> StreamingResponse:
    """A blocked message's whole reply: one `final` frame and no thread_id frame.

    Without a thread_id frame the frontend keeps the thread id it already has:
    none for a first message, so the visitor's next message starts fresh.
    """
    event = AgentEvent(type="final", text=refusal, stopped_reason="blocked")

    async def _one_frame():
        yield f"data: {json.dumps(dataclasses.asdict(event))}\n\n"

    return StreamingResponse(
        _one_frame(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/threads")
@limiter.limit(default_limit)
async def list_threads(request: Request, _auth: None = Depends(require_api_key)) -> dict:
    run_store = await _get_run_store()
    graph = (await _get_runtime()).graph
    rows = await run_store.list_threads(request.state.sid)

    async def _summarize(row: dict) -> dict:
        try:
            messages = await _thread_state_messages(graph, row["thread_id"])
            title = _title_from(messages) if messages else ""
        except Exception:
            title = ""
        return {**row, "title": title}

    threads = await asyncio.gather(*(_summarize(r) for r in rows))
    return {"threads": list(threads)}


@app.get("/threads/{thread_id}")
@limiter.limit(default_limit)
async def thread_messages(request: Request, thread_id: str, _auth: None = Depends(require_api_key)) -> dict:
    await _require_owned_thread(request, thread_id)
    runtime = await _get_runtime()
    messages = await _thread_state_messages(runtime.graph, thread_id)
    if messages is None:
        raise HTTPException(status_code=404, detail="unknown thread")
    return {
        "thread_id": thread_id,
        "messages": egress.transcript_for_browser(
            messages, show_tool_details=runtime.settings.show_tool_details
        ),
    }


# ---------------------------------------------------------------------------
# Shared SSE generator
# ---------------------------------------------------------------------------

def _make_sse_generator(
    thread_id: str,
    event_queue: asyncio.Queue,
    task: asyncio.Task,
    *,
    show_tool_details: bool,
):
    async def _sse():
        try:
            yield f"data: {json.dumps({'thread_id': thread_id})}\n\n"
            while True:
                item = await event_queue.get()
                if item is None:
                    break
                # Every frame passes the egress filter: only what a browser may see.
                event = egress.to_browser(item, show_tool_details=show_tool_details)
                if event is not None:
                    yield f"data: {json.dumps(dataclasses.asdict(event))}\n\n"
        finally:
            if not task.done():
                task.cancel()

    return _sse()


async def _run_graph(
    graph,
    invoke_arg,
    config: dict,
    thread_id: str,
    run_id: str,
    event_queue: asyncio.Queue,
    accumulator: TokenAccumulator,
    stopped_reason_holder: list[str],
    run_store: RunStore,
    durability: Durability | None = None,
) -> None:
    # The visitor's language, for an error sentence (VisitorLanguage says why it's wrapped).
    language = configured_language(config.get("configurable") or {})
    try:
        result = await graph.ainvoke(invoke_arg, config, durability=durability)
        # Surface any interrupt payloads AFTER ainvoke returns so that resume
        # reruns of the same node don't fire a duplicate interrupt event into
        # the new SSE stream.
        for intr in (result or {}).get("__interrupt__", ()):
            stopped_reason_holder[0] = "interrupted"
            # With the interrupt's id, which /resume must name: an answer then only
            # ever reaches the interrupt it was given for.
            await event_queue.put(AgentEvent(
                type="interrupt", args={**intr.value, "interrupt_id": intr.id}
            ))
    except asyncio.CancelledError:
        stopped_reason_holder[0] = "cancelled"
        await event_queue.put(AgentEvent(type="error", text="cancelled"))
        raise
    except ContentFiltered as exc:
        # The provider's filter refused this visitor's message (or the answer
        # to it): expected, so one line, never the message text or the sid.
        logging.getLogger(__name__).warning(
            "content filter stopped thread_id=%s run_id=%s stage=%s categories=%s",
            thread_id, run_id, exc.stage, ",".join(exc.categories) or "-",
        )
        stopped_reason_holder[0] = "content_filter"
        await event_queue.put(egress.error_event(exc, language))
    except Exception as exc:
        logging.getLogger(__name__).exception(
            "agent run failed for thread_id=%s run_id=%s", thread_id, run_id
        )
        stopped_reason_holder[0] = "error"
        await event_queue.put(egress.error_event(exc, language))
    finally:
        _running.pop(thread_id, None)  # the run's claim on the thread (_claim_thread)
        # Shield finish_run so it completes even if the task is being cancelled
        # (the SSE generator's finally block calls task.cancel() once it sees None).
        # finish_run must land before we send the sentinel so the task is already
        # done by the time the generator can cancel it.
        try:
            await asyncio.shield(
                run_store.finish_run(run_id, accumulator, stopped_reason_holder[0])
            )
        except asyncio.CancelledError:
            pass
        await event_queue.put(None)


# ---------------------------------------------------------------------------
# One run per thread
# ---------------------------------------------------------------------------

# Starts a claimed thread's run: takes _run_graph's coroutine, returns its task.
_StartRun = Callable[[Coroutine[Any, Any, None]], asyncio.Task]


@contextmanager
def _claim_thread(thread_id: str, sid: str) -> Iterator[_StartRun]:
    """Hold thread_id for one run, or refuse with 409 while another run holds it.

    Two runs of one thread would both continue from its last checkpoint: two answers
    to one approval would each run its tools, two messages would each extend the same
    history. Nothing is awaited between the check and the reservation, so the claim
    is atomic on the event loop. The block gets `start`, which creates the run's task
    and hands it the claim; _run_graph releases it when the run ends. A block that
    leaves without starting a run (a 409, a blocked message, an error) releases it.

    One process only: with several API replicas the claim would have to live in the
    database.
    """
    holder = _running.get(thread_id)
    # A done task can still be listed: one cancelled before its first step never
    # reaches _run_graph's finally.
    if holder is not None and (holder[1] is None or not holder[1].done()):
        raise HTTPException(status_code=409, detail="a reply is still running in this thread")
    _running[thread_id] = (sid, None)
    started = False

    def start(run: Coroutine[Any, Any, None]) -> asyncio.Task:
        nonlocal started
        task = asyncio.create_task(run)
        _running[thread_id] = (sid, task)
        started = True
        return task

    try:
        yield start
    finally:
        if not started:
            _running.pop(thread_id, None)


# ---------------------------------------------------------------------------
# Streaming endpoint
# ---------------------------------------------------------------------------

@app.post("/chat/stream")
@limiter.limit(strict_limit)
async def chat_stream(request: Request, req: ChatRequest, _auth: None = Depends(require_api_key)) -> StreamingResponse:
    """Stream agent events as Server-Sent Events.

    First SSE frame: ``{"thread_id": "<uuid>"}``
    Subsequent frames: each AgentEvent serialized with dataclasses.asdict().
    Stream ends after a ``final``, ``interrupt``, or ``error`` event.

    A message the input guard blocks gets one ``final`` frame with the refusal
    (``stopped_reason: "blocked"``) and nothing else: no thread_id frame, no
    run, no checkpoint write. So does a message whose run the store cannot
    record, with the "unavailable" sentence.

    409 while another run holds the thread (see _claim_thread).
    """
    if req.thread_id:
        # Thread ids are server-issued only: a caller may continue a thread
        # this session started, but not name one it doesn't already own.
        # Without this, a guessed/shared thread_id both leaks another
        # visitor's history into this response (it feeds the graph as prior
        # state) and hands this session co-ownership going forward, since
        # start_run below would record it as an owner too.
        await _require_owned_thread(request, req.thread_id)
    thread_id = req.thread_id or str(uuid.uuid4())
    with _claim_thread(thread_id, request.state.sid) as start:
        return await _start_chat(request, req, thread_id, start)


async def _start_chat(
    request: Request, req: ChatRequest, thread_id: str, start: _StartRun
) -> StreamingResponse:
    """chat_stream once the thread is claimed: screen the message, then start its run."""
    runtime = await _get_runtime()
    # Everything below runs, screens and records against the one entry agent
    # built at startup (HARNESS_AGENT), never a client-supplied name.
    settings = runtime.settings
    graph = runtime.graph
    agent_name = settings.agent
    run_store = await _get_run_store()
    run_id = str(uuid.uuid4())

    guard = _get_input_guard()
    decision = await guard.screen(
        await _guard_context(guard, req, runtime, run_store)
    )
    decision_id = None
    if decision.stage != "none":
        decision_id = await run_store.record_guard_decision(
            decision,
            session_id=request.state.sid,
            thread_id=thread_id if decision.allowed else req.thread_id,
            run_id=run_id if decision.allowed else None,
            message=req.message,
        )
    if not decision.allowed:
        # Never the message text or the sid: those live only in the database.
        logging.getLogger(__name__).info(
            "input guard blocked a message decision_id=%s reason=%s probabilities=%s",
            decision_id, decision.reason, decision.probabilities,
        )
        return _blocked_response(decision.refusal or "")

    accumulator = TokenAccumulator()
    stopped_reason_holder: list[str] = ["unknown"]
    event_queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()
    config = {
        "configurable": {
            "thread_id": thread_id,
            "event_queue": event_queue,
            "token_accumulator": accumulator,
            "stopped_reason_holder": stopped_reason_holder,
            # Found by the guard; English when it did not answer. Never stored.
            "visitor_language": VisitorLanguage(decision.language),
        },
    }
    input_state = {
        "messages": [Message(role=Role.USER, content=req.message)],
        "iteration": 0,
        "max_iterations": settings.max_iterations,
        "model_override": req.model if settings.llm_backend in _MODEL_OVERRIDE_SAFE_BACKENDS else None,
    }

    if not await run_store.start_run(
        run_id, thread_id, agent_name, settings.llm_backend, request.state.sid
    ):
        # Fail closed: its tokens would never count toward the daily budget, and the
        # visitor could not reopen the thread.
        return _blocked_response(visitor_text("unavailable", decision.language))

    task = start(_run_graph(
        graph, input_state, config, thread_id, run_id,
        event_queue, accumulator, stopped_reason_holder, run_store,
    ))

    return StreamingResponse(
        _make_sse_generator(
            thread_id, event_queue, task, show_tool_details=settings.show_tool_details
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Resume endpoint
# ---------------------------------------------------------------------------

@app.post("/resume/{thread_id}")
@limiter.limit(strict_limit)
async def resume_run(request: Request, thread_id: str, req: ResumeRequest, _auth: None = Depends(require_api_key)) -> StreamingResponse:
    """Answer the interrupt a paused run is waiting on, and stream the rest of the run.

    The answer names its interrupt (``interrupt_id``, from the interrupt frame's
    args): 409 unless that interrupt is pending, so an answer sent twice or from
    another tab never lands on the card after it. 409 also while another run holds
    the thread. 503, with the card still pending, when the run cannot be recorded.

    Response: same SSE stream as /chat/stream (starts with thread_id frame).
    """
    await _require_owned_thread(request, thread_id)
    with _claim_thread(thread_id, request.state.sid) as start:
        return await _start_resume(request, thread_id, req, start)


def _refuse_unscreened_feedback(decision: ResumeDecision, settings: Settings) -> None:
    """422 for feedback that would reach the model without the screening a message gets.

    Feedback is free text the model reads, as a chat message is, but /resume has no
    input guard: where the guard is on, feedback is refused, and so is feedback longer
    than a message may be. An approval or a denial carries no text and always passes.
    Refused before the run starts, so the call stays unrun and its card pending.
    """
    if decision.feedback is None:
        return
    if settings.input_guard_enabled:
        raise HTTPException(
            status_code=422, detail="feedback is refused while the input guard is on"
        )
    limit = settings.max_message_chars
    if limit and len(decision.feedback) > limit:
        raise HTTPException(
            status_code=422, detail=f"feedback is longer than {limit} characters"
        )


async def _start_resume(
    request: Request, thread_id: str, req: ResumeRequest, start: _StartRun
) -> StreamingResponse:
    """resume_run once the thread is claimed: check the answer, then start the run."""
    runtime = await _get_runtime()
    settings = runtime.settings
    graph = runtime.graph
    _refuse_unscreened_feedback(req.decision, settings)
    # Only a run paused on an interrupt can be resumed. Resuming a thread whose
    # last step was cancelled or failed would re-run the model, outside the
    # input guard's limits.
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    if not snapshot.interrupts:
        raise HTTPException(status_code=409, detail="nothing to resume")
    if req.interrupt_id not in {pending.id for pending in snapshot.interrupts}:
        # Answered already (a second tab, a retried request), or never issued.
        raise HTTPException(status_code=409, detail="that interrupt is not pending")
    run_id = str(uuid.uuid4())

    accumulator = TokenAccumulator()
    stopped_reason_holder: list[str] = ["unknown"]
    event_queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()
    config = {
        "configurable": {
            "thread_id": thread_id,
            "event_queue": event_queue,
            "token_accumulator": accumulator,
            "stopped_reason_holder": stopped_reason_holder,
        },
    }

    run_store = await _get_run_store()
    if not await run_store.start_run(
        run_id, thread_id, settings.agent, settings.llm_backend, request.state.sid
    ):
        # As for a message. Refused before the run starts, so the call stays unrun
        # and its card pending.
        raise HTTPException(status_code=503, detail="unavailable, try again")

    # Keyed by the interrupt's id, the decision reaches that interrupt and no other.
    # "sync" saves each step before the next starts. By default LangGraph saves a step
    # while the next one runs, so the call this answer approves would run before the
    # answer was saved, and run again if the save failed and the card were answered once
    # more. Chat runs keep the default: no approved call runs in them.
    task = start(_run_graph(
        graph, Command(resume={req.interrupt_id: req.decision.model_dump(exclude_none=True)}),
        config, thread_id, run_id, event_queue, accumulator, stopped_reason_holder, run_store,
        durability="sync",
    ))

    return StreamingResponse(
        _make_sse_generator(
            thread_id, event_queue, task, show_tool_details=settings.show_tool_details
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Cancel endpoint
# ---------------------------------------------------------------------------

@app.post("/cancel/{thread_id}")
@limiter.limit(default_limit)
async def cancel_run(request: Request, thread_id: str, _auth: None = Depends(require_api_key)) -> dict:
    """Cancel a running streaming agent task by thread_id."""
    entry = _running.get(thread_id)
    if entry is not None:
        owner, task = entry
        if owner == request.state.sid and task is not None and not task.done():
            task.cancel()
            return {"status": "cancelled", "thread_id": thread_id}
    return {"status": "not_found", "thread_id": thread_id}
