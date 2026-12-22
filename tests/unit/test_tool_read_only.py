"""What each tool declares about changing things.

The calculator, the lookups and the file readers only read. `remember` and `edit_file`
change something, and ask a person first.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from harness.adapters.embedding.fake import FakeEmbedder
from harness.adapters.memory.in_memory import InMemoryLongTerm
from harness.adapters.tools.calculator import CalculatorTool
from harness.adapters.tools.files import EditFileTool, ListFilesTool, ReadFileTool
from harness.adapters.tools.recall import RecallTool
from harness.adapters.tools.remember import RememberTool
from harness.adapters.tools.search_documents import SearchDocumentsTool
from harness.adapters.tools.wiki import ReadWikiIndexTool, ReadWikiPageTool
from harness.adapters.tools.workspace import Workspace
from harness.adapters.vectorstore.in_memory import InMemoryVectorStore
from harness.core.rag.serve import Retriever
from harness.core.tools.base import ApprovalTool
from harness.core.wiki import Wiki, WikiPage


def _workspace(tmp_path: Path) -> Workspace:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, capture_output=True)
    return Workspace(tmp_path)


def _search_documents() -> SearchDocumentsTool:
    store = InMemoryVectorStore()
    return SearchDocumentsTool(
        Retriever(embedder=FakeEmbedder(dimension=4), vector_store=store), store, "papers"
    )


def _wiki() -> Wiki:
    return Wiki({"index": WikiPage("index", "Index", "- nothing yet")})


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda tmp_path: CalculatorTool(), id="calculator"),
        pytest.param(lambda tmp_path: RecallTool(InMemoryLongTerm()), id="recall"),
        pytest.param(lambda tmp_path: _search_documents(), id="search_documents"),
        pytest.param(lambda tmp_path: ReadWikiIndexTool(_wiki()), id="read_wiki_index"),
        pytest.param(lambda tmp_path: ReadWikiPageTool(_wiki()), id="read_wiki_page"),
        pytest.param(lambda tmp_path: ReadFileTool(_workspace(tmp_path)), id="read_file"),
        pytest.param(lambda tmp_path: ListFilesTool(_workspace(tmp_path)), id="list_files"),
    ],
)
def test_a_tool_that_only_reads_says_so(make, tmp_path):
    assert make(tmp_path).spec.read_only is True


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda tmp_path: RememberTool(InMemoryLongTerm()), id="remember"),
        pytest.param(lambda tmp_path: EditFileTool(_workspace(tmp_path)), id="edit_file"),
    ],
)
def test_a_tool_that_changes_something_is_not_read_only_and_asks(make, tmp_path):
    tool = make(tmp_path)

    assert tool.spec.read_only is False
    assert isinstance(tool, ApprovalTool)
