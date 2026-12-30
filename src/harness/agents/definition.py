"""The contract every agent folder implements.

An agent is a folder src/harness/agents/<name>/ whose agent.py defines AGENT,
an AgentDefinition. orchestration.agents.load_agent imports it by name, and
orchestration.build compiles it on the shared loop (orchestration/loop.py).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from harness.config.settings import Settings
from harness.core.language import Language
from harness.core.memory.store import LongTermMemory
from harness.core.rag.ports import Retriever, VectorStore
from harness.core.tools.registry import ToolRegistry
from harness.core.wiki import Wiki


@dataclass(frozen=True)
class ToolDeps:
    """Shared infrastructure an agent's tools may use, built once by orchestration.build."""

    settings: Settings
    long_term: LongTermMemory
    retriever: Retriever | None  # None when the RAG backend is unavailable
    vector_store: VectorStore | None
    collections: tuple[str, ...]
    # Why RAG is unavailable: an agent that cannot work without it raises from
    # its tools factory with this chained, so startup shows the real cause.
    rag_error: BaseException | None = None
    # The wiki, when a source is configured and it loaded; wiki_error says why it
    # didn't, so an agent that cannot work without it fails with the real cause.
    wiki: Wiki | None = None
    wiki_error: BaseException | None = None


@dataclass(frozen=True)
class AgentDefinition:
    name: str  # must equal the agent's folder name
    prompt: str
    tools: Callable[[ToolDeps], ToolRegistry]
    # Pin: a LiteLLM profile name, or an Azure deployment on the azure backend.
    model: str | None = None
    # Rules for replies in one language, added to the prompt only while the guard judges
    # that the visitor writes in it. Without the guard, and after /resume, every visitor
    # counts as English.
    language_notes: Mapping[Language, str] = field(default_factory=dict)
