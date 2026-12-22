"""What the recall tool answers the model with."""
from __future__ import annotations

from harness.adapters.memory.in_memory import InMemoryLongTerm
from harness.adapters.tools.recall import RecallTool


async def test_recall_says_when_it_finds_nothing():
    result = await RecallTool(InMemoryLongTerm()).run({"query": "madrid"})

    assert result == "No relevant memories found."


async def test_recall_lists_each_hit_with_its_score():
    memory = InMemoryLongTerm()
    await memory.write("Luis lives in Madrid")

    result = await RecallTool(memory).run({"query": "madrid"})

    assert result == "- (1.00) Luis lives in Madrid"


async def test_recall_returns_no_more_hits_than_k():
    memory = InMemoryLongTerm()
    for fact in ("fact one", "fact two", "fact three"):
        await memory.write(fact)

    result = await RecallTool(memory).run({"query": "fact", "k": 2})

    assert result.count("- (") == 2
