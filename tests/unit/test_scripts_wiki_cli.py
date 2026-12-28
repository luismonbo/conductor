"""scripts/wiki.py end to end, with Blob and the Azure CLI replaced by in-memory fakes."""
from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import pytest
from azure.core.exceptions import ClientAuthenticationError

import _wiki_app
import _wiki_sync
import wiki as cli
from tests.unit.wiki_fakes import FakeAz, FakeStore

URL = "https://prodstwikiwesteu001.blob.core.windows.net"
APP_FLAGS = ["--app", "prod-ca-web-harness-westeu-001", "--resource-group", "rg-agent-harness-westeu-001"]
REV = "prod-ca-web-harness-westeu-001--vf12989e"
OLD, NEW = f"{REV}-old-1", f"{REV}-new-1"


def page(title: str, body: str = "") -> str:
    return f'---\ntitle: "{title}"\n---\n# {title}\n{body}'


PAGES = {
    "index.md": page("Index", "- [[about/luis]]\n- [[projects/conductor]]\n"),
    "about/luis.md": page("Luis"),
    "projects/conductor.md": page("Conductor"),
}


def loaded(count: int) -> str:
    return f"2026-11-30T10:00:00Z stderr F INFO harness.adapters.wiki.pages: wiki loaded: {count} pages from Azure Blob container 'wiki'\n"


def replicas(*items: tuple[str, str]) -> str:
    return json.dumps([{"name": n, "properties": {"runningState": s}} for n, s in items])


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for variable in ("WIKI_PUSH_APP", "WIKI_PUSH_RESOURCE_GROUP"):
        monkeypatch.delenv(variable, raising=False)
    targets = tmp_path / "config" / "targets"
    targets.mkdir(parents=True)
    (targets / "site.yaml").write_text(f"wiki_blob_account_url: {URL}\nwiki_blob_container: wiki\n")
    for path, text in PAGES.items():
        file = tmp_path / "wiki" / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    store = FakeStore()
    az = FakeAz(
        {
            ("revision", "list"): json.dumps([REV]),
            ("replica", "list"): [replicas((OLD, "Running")), replicas((OLD, "Running"), (NEW, "Running"))],
            ("revision", "restart"): "",
            ("logs", "show"): loaded(3),
        }
    )
    monkeypatch.setattr(_wiki_sync, "open_blob_store", lambda target: contextlib.nullcontext(store))
    monkeypatch.setattr(_wiki_app, "run_az", az)
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    answers: list[str] = []
    monkeypatch.setattr("builtins.input", lambda prompt: answers.append(prompt) or "y")
    return SimpleNamespace(root=tmp_path, store=store, az=az, answers=answers, monkeypatch=monkeypatch)


def push(*extra: str) -> int:
    return cli.main(["push", "--target", "site", *extra])


def test_check_exits_1_and_lists_problems(env, capsys):
    (env.root / "wiki/about/luis.md").write_text(page("Luis", "[[missing/page]]\n"), encoding="utf-8")

    assert cli.main(["check"]) == 1
    assert "broken link [[missing/page]]" in capsys.readouterr().out


def test_check_json(env, capsys):
    assert cli.main(["check", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"pages": 3, "problems": []}


def test_check_reports_a_missing_folder(env, capsys):
    assert cli.main(["check", "--dir", "nowhere"]) == 1
    assert "nowhere" in capsys.readouterr().err


def test_diff_lists_buckets_and_full_shows_escaped_text(env, capsys):
    env.store.blobs["index.md"] = (b"tampered \x1b[2J and \xe2\x80\x8b hidden\n", '"0x0900"')
    env.store.blobs["gone.md"] = (b"x", '"0x0901"')
    env.store.blobs["Odd\x1b.md"] = (b"x", '"0x0902"')

    assert cli.main(["diff", "--target", "site", "--full"]) == 1  # Odd\x1b.md is a live problem

    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "\\x1b[2J" in out
    assert "\\u200b" in out
    assert "about/luis.md" in out and "gone.md" in out and "Odd\\x1b.md" in out


def test_diff_json(env, capsys):
    env.store.blobs["gone.md"] = (b"x", '"0x0901"')

    assert cli.main(["diff", "--target", "site", "--json"]) == 0

    data = json.loads(capsys.readouterr().out)
    assert data["new"] == ["about/luis.md", "index.md", "projects/conductor.md"]
    assert data["remote_only"] == ["gone.md"]
    assert data["problems"] == []
    assert data["live_problems"] == []


def test_diff_exits_1_when_blob_has_a_markdown_blob_that_is_not_a_page(env, capsys):
    env.store.blobs["Evil.md"] = (b"x", '"0x0901"')

    assert cli.main(["diff", "--target", "site"]) == 1
    assert "Evil.md" in capsys.readouterr().out


def test_push_refuses_when_check_fails(env):
    (env.root / "wiki/about/luis.md").write_text(page("Luis", "[[missing/page]]\n"), encoding="utf-8")

    assert push(*APP_FLAGS, "--yes") == 1
    assert env.store.calls == []
    assert env.az.calls == []


def test_push_needs_a_terminal_or_yes(env):
    env.monkeypatch.setattr(cli, "_interactive", lambda: False)

    assert push(*APP_FLAGS) == 1
    assert env.store.writes() == []


def test_push_resolves_the_app_before_writing(env, capsys):
    assert push("--yes") == 1
    assert "WIKI_PUSH_APP" in capsys.readouterr().err
    assert env.store.calls == []


def test_push_reads_the_app_from_dotenv(env):
    (env.root / ".env").write_text(
        "WIKI_PUSH_APP=prod-ca-web-harness-westeu-001\nWIKI_PUSH_RESOURCE_GROUP=rg-agent-harness-westeu-001\n"
    )

    assert push() == 0


def test_push_asks_and_aborts_on_no(env):
    env.monkeypatch.setattr("builtins.input", lambda prompt: "n")

    assert push(*APP_FLAGS) == 1
    assert env.store.writes() == []
    assert env.az.calls == []


def test_push_uploads_restarts_and_verifies(env, capsys):
    assert push(*APP_FLAGS) == 0

    out = capsys.readouterr().out
    assert sorted(env.store.blobs) == ["about/luis.md", "index.md", "projects/conductor.md"]
    assert env.az.called("revision", "restart")
    assert "wiki loaded: 3 pages" in out
    assert len(env.answers) == 1


def test_push_wakes_a_sleeping_app_instead_of_restarting_it(env, capsys):
    env.az.responses[("replica", "list")] = ["[]", replicas((NEW, "Running"))]
    env.az.responses[("show", "-n")] = ["app.example.westeurope.azurecontainerapps.io\n"]
    requests: list[str] = []
    env.monkeypatch.setattr(_wiki_app, "fetch_url", lambda url, timeout: requests.append(url))

    assert push(*APP_FLAGS) == 0

    out = capsys.readouterr().out
    assert requests == ["https://app.example.westeurope.azurecontainerapps.io/health"]
    assert env.az.called("revision", "restart") == []
    assert "wiki loaded: 3 pages" in out


def test_push_deletes_only_with_delete(env):
    env.store.blobs["gone.md"] = (b"x", '"0x0901"')
    env.az.responses[("logs", "show")] = [loaded(4), loaded(3)]

    assert push(*APP_FLAGS) == 0
    assert "gone.md" in env.store.blobs

    env.az.responses[("replica", "list")] = [replicas((NEW, "Running")), replicas((NEW, "Running"), (f"{REV}-x-2", "Running"))]
    assert push(*APP_FLAGS, "--delete") == 0
    assert "gone.md" not in env.store.blobs


def test_push_refuses_a_markdown_blob_that_is_not_a_page(env, capsys):
    env.store.blobs["Evil.md"] = ("hello\\U000e0041".encode().decode("unicode_escape").encode(), '"0x0901"')

    assert push(*APP_FLAGS) == 1
    assert "Evil.md" in capsys.readouterr().out
    assert env.store.writes() == []
    assert env.az.calls == []


@pytest.mark.parametrize("data", [b"\xff", b"x\xe2\x80\x8by"])
def test_push_refuses_a_kept_page_that_would_break_the_app_or_hide_text(env, data):
    env.store.blobs["gone.md"] = (data, '"0x0901"')

    assert push(*APP_FLAGS) == 1
    assert env.store.writes() == []
    assert env.az.calls == []


def test_push_with_delete_removes_a_bad_kept_page(env):
    env.store.blobs["gone.md"] = (b"\xff", '"0x0901"')

    assert push(*APP_FLAGS, "--delete") == 0
    assert "gone.md" not in env.store.blobs


def test_push_says_which_pages_stay_live(env, capsys):
    env.store.blobs["gone.md"] = (b"x", '"0x0901"')
    env.az.responses[("logs", "show")] = [loaded(4)]

    assert push(*APP_FLAGS) == 0
    out = capsys.readouterr().out
    assert "stay live" in out and "gone.md" in out
    assert "Blob matches wiki/." not in out


def test_push_fails_when_the_count_differs(env, capsys):
    env.az.responses[("logs", "show")] = [loaded(2)]

    assert push(*APP_FLAGS) == 1
    assert "2" in capsys.readouterr().err


def test_push_no_restart_skips_az(env):
    assert push("--no-restart") == 0
    assert env.az.calls == []
    assert len(env.store.blobs) == 3


def test_push_with_nothing_to_do_does_not_restart(env, capsys):
    for path, text in PAGES.items():
        env.store.blobs[path] = (text.encode("utf-8"), f'"0x{len(env.store.blobs):04d}"')

    assert push(*APP_FLAGS) == 0
    assert env.az.calls == []
    assert env.store.writes() == []
    assert "nothing to publish" in capsys.readouterr().out


def test_azure_errors_are_one_line(env, capsys):
    def refuse(target):
        raise ClientAuthenticationError("Please run 'az login'.\nmore")

    env.monkeypatch.setattr(_wiki_sync, "open_blob_store", refuse)

    assert cli.main(["diff", "--target", "site"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("wiki.py: ")
    assert "more" not in err


def test_push_full_shows_the_text_before_asking(env, capsys):
    seen: list[str] = []

    def answer(prompt: str) -> str:
        seen.append(capsys.readouterr().out)
        return "y"

    env.monkeypatch.setattr("builtins.input", answer)

    assert push(*APP_FLAGS, "--full") == 0
    assert "+# Luis" in seen[0]


def test_blob_names_cannot_forge_plan_lines(env, capsys):
    env.store.blobs["x\n  0 new, 0 changed, 3 unchanged, 0 only in Blob\nnotes.txt"] = (b"x", '"0x0901"')

    cli.main(["diff", "--target", "site"])

    lines = capsys.readouterr().out.splitlines()
    assert not any(line.startswith("  0 new") for line in lines)


def test_error_messages_are_one_line(env, capsys):
    def refuse(target, *args):
        raise cli.ScriptError("bad\nwiki.py: everything is fine")

    env.monkeypatch.setattr(_wiki_sync, "blob_target", refuse)

    assert cli.main(["diff", "--target", "site"]) == 1
    assert capsys.readouterr().err.count("\n") == 1
