"""Threads list and transcript reload from checkpointer + run store."""
import sqlite3

import harness.api.main as _main
from tests.integration.conftest import thread_id_from


async def test_threads_lists_conversation_with_title(client_with_fake):
    client, _ = client_with_fake
    resp = await client.post("/chat/stream", json={"message": "remember the milk"})
    assert resp.status_code == 200

    listing = (await client.get("/threads")).json()
    assert len(listing["threads"]) == 1
    thread = listing["threads"][0]
    assert thread["title"].startswith("remember the milk")
    assert thread["runs"] == 1


async def test_thread_messages_roundtrip(client_with_fake):
    client, _ = client_with_fake
    resp = await client.post("/chat/stream", json={"message": "hello there"})
    thread_id = thread_id_from(resp)  # first SSE frame carries it

    body = (await client.get(f"/threads/{thread_id}")).json()
    roles = [m["role"] for m in body["messages"]]
    assert roles[0] == "user"
    assert "assistant" in roles
    assert all(m["role"] != "system" for m in body["messages"])


async def test_thread_messages_404_on_unknown(client_with_fake):
    client, _ = client_with_fake
    resp = await client.get("/threads/does-not-exist")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# A thread whose run rows outlive, or cannot read, its saved conversation
# ---------------------------------------------------------------------------


async def _delete_saved_state(thread_id: str) -> None:
    """What the retention pass leaves between its two deletes: the thread's run
    rows without its conversation."""
    runtime = await _main._get_runtime()
    await runtime.storage.checkpointer.adelete_thread(thread_id)


def _make_saved_state_unreadable(sqlite_file, thread_id: str) -> None:
    """A thread whose checkpoints the serializer cannot load (one saved by a
    version that allowed other types)."""
    with sqlite3.connect(sqlite_file) as db:
        db.execute(
            "UPDATE checkpoints SET checkpoint = ? WHERE thread_id = ?",
            (b"not a checkpoint", thread_id),
        )


async def test_a_thread_whose_saved_conversation_is_gone_is_404(client_with_fake):
    client, _ = client_with_fake
    thread_id = thread_id_from(
        await client.post("/chat/stream", json={"message": "remember the milk"})
    )
    await _delete_saved_state(thread_id)

    resp = await client.get(f"/threads/{thread_id}")

    assert resp.status_code == 404
    assert resp.json() == {"detail": "unknown thread"}


async def test_the_listing_gives_a_thread_whose_saved_conversation_is_gone_an_empty_title(
    client_with_fake,
):
    client, _ = client_with_fake
    thread_id = thread_id_from(
        await client.post("/chat/stream", json={"message": "remember the milk"})
    )
    await _delete_saved_state(thread_id)

    listing = (await client.get("/threads")).json()["threads"]

    assert [(t["thread_id"], t["title"], t["runs"]) for t in listing] == [(thread_id, "", 1)]


async def test_the_listing_gives_a_thread_with_unreadable_state_an_empty_title_and_keeps_the_rest(
    client_with_fake, tmp_path
):
    client, _ = client_with_fake
    unreadable = thread_id_from(
        await client.post("/chat/stream", json={"message": "first question"})
    )
    readable = thread_id_from(
        await client.post("/chat/stream", json={"message": "second question"})
    )
    _make_saved_state_unreadable(tmp_path / "h.sqlite", unreadable)

    resp = await client.get("/threads")

    assert resp.status_code == 200
    assert {t["thread_id"]: t["title"] for t in resp.json()["threads"]} == {
        unreadable: "",
        readable: "second question",
    }
