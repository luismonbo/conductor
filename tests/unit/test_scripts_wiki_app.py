"""scripts/_wiki_app.py: restarting the Container App through `az` and checking the wiki it loaded."""
from __future__ import annotations

import io
import json
import subprocess
import urllib.error
from types import SimpleNamespace

import pytest

import _wiki_app as wa
from _common import ScriptError
from tests.unit.wiki_fakes import FakeAz

APP = "prod-ca-web-harness-westeu-001"
RG = "rg-agent-harness-westeu-001"
REV = f"{APP}--vf12989e"
REF = wa.AppRef(app=APP, resource_group=RG)
LOADED = (
    "2026-11-29T22:31:34.4056938Z stderr F 2026-11-29 22:31:34,405 INFO "
    "harness.adapters.wiki.pages: wiki loaded: 37 pages from Azure Blob container 'wiki'"
)


def replicas(*items: tuple[str, str]) -> str:
    return json.dumps([{"name": name, "properties": {"runningState": state}} for name, state in items])


class Clock:
    def __init__(self, *times: float) -> None:
        self.times = list(times)

    def __call__(self) -> float:
        return self.times.pop(0) if len(self.times) > 1 else self.times[0]


def test_run_az_uses_an_argument_list_without_shell(monkeypatch):
    seen = {}

    def fake_run(command, **kwargs):
        seen["command"], seen["kwargs"] = command, kwargs
        return SimpleNamespace(returncode=0, stdout="out", stderr="")

    monkeypatch.setattr(wa.subprocess, "run", fake_run)

    assert wa.run_az(["containerapp", "revision", "list"], 30) == "out"
    assert seen["command"] == ["az", "containerapp", "revision", "list"]
    assert seen["kwargs"]["shell"] is False
    assert seen["kwargs"]["timeout"] == 30


def test_run_az_reports_the_first_stderr_line(monkeypatch):
    stderr = "\nERROR: Please run 'az login' to setup account.\nmore detail\n"
    monkeypatch.setattr(wa.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr=stderr))

    with pytest.raises(ScriptError, match="Please run 'az login'") as caught:
        wa.run_az(["containerapp", "revision", "list"], 30)

    assert "more detail" not in str(caught.value)


def test_run_az_explains_a_missing_cli(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("az")

    monkeypatch.setattr(wa.subprocess, "run", missing)

    with pytest.raises(ScriptError, match="Azure CLI"):
        wa.run_az(["containerapp", "revision", "list"], 30)


def test_run_az_reports_a_timeout(monkeypatch):
    def slow(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="az", timeout=30)

    monkeypatch.setattr(wa.subprocess, "run", slow)

    with pytest.raises(ScriptError, match="timed out"):
        wa.run_az(["containerapp", "revision", "list"], 30)


def test_app_ref_accepts_real_names():
    assert wa.app_ref(APP, RG) == REF


@pytest.mark.parametrize(
    "app,rg",
    [("App", RG), ("a;rm -rf /", RG), ("a--b", RG), (APP, "rg."), (APP, "rg && x"), (APP, "rg\nx"), (APP, "rgé")],
)
def test_app_ref_rejects_invalid_names(app, rg):
    with pytest.raises(ScriptError):
        wa.app_ref(app, rg)


@pytest.mark.parametrize("app,rg,variable", [(None, RG, "WIKI_PUSH_APP"), (APP, "", "WIKI_PUSH_RESOURCE_GROUP")])
def test_app_ref_names_the_missing_setting(app, rg, variable):
    with pytest.raises(ScriptError, match=variable):
        wa.app_ref(app, rg)


def test_active_revision_returns_the_one_active_revision():
    az = FakeAz({("revision", "list"): json.dumps([REV])})

    assert wa.active_revision(az, REF) == REV
    args = az.called("revision", "list")[0]
    assert args[args.index("--query") + 1] == "[?properties.active].name"
    assert args[-2:] == ["-o", "json"]


@pytest.mark.parametrize("output", ["[]", json.dumps(["a-1", "b-2"]), "{}"])
def test_active_revision_requires_exactly_one(output):
    with pytest.raises(ScriptError, match="active revision"):
        wa.active_revision(FakeAz({("revision", "list"): output}), REF)


def test_active_revision_validates_the_returned_name():
    with pytest.raises(ScriptError):
        wa.active_revision(FakeAz({("revision", "list"): json.dumps(["bad name!"])}), REF)


def test_active_revision_reports_output_that_is_not_json():
    with pytest.raises(ScriptError, match="JSON"):
        wa.active_revision(FakeAz({("revision", "list"): "oops"}), REF)


def test_restart_passes_the_names_as_separate_arguments():
    az = FakeAz({("revision", "restart"): ""})

    wa.restart(az, REF, REV)

    assert az.called("revision", "restart") == [
        ["containerapp", "revision", "restart", "-n", APP, "-g", RG, "--revision", REV, "-o", "none"]
    ]


def test_replica_names():
    az = FakeAz({("replica", "list"): replicas((f"{REV}-old", "Running"))})

    assert wa.replica_names(az, REF, REV) == {f"{REV}-old"}


@pytest.mark.parametrize("item", [{"name": f"{REV}-x", "properties": "odd"}, "odd", {"properties": {}}])
def test_malformed_replica_output_is_a_script_error_or_not_running(item):
    az = FakeAz({("replica", "list"): json.dumps([item])})

    try:
        names = wa.replica_names(az, REF, REV)
    except ScriptError:
        return
    assert names == {f"{REV}-x"}


def test_wait_ignores_old_and_not_running_replicas():
    old, new = f"{REV}-old", f"{REV}-new"
    az = FakeAz(
        {
            ("replica", "list"): [
                replicas((old, "Running"), (new, "NotRunning")),
                replicas((old, "NotRunning"), (new, "Running")),
            ]
        }
    )
    pauses: list[float] = []

    found = wa.wait_for_new_replica(az, REF, REV, {old}, timeout=600, poll=15, sleep=pauses.append, clock=Clock(0))

    assert found == new
    assert pauses == [15]


def test_wait_times_out_with_what_it_saw():
    az = FakeAz({("replica", "list"): replicas((f"{REV}-old", "Running"), (f"{REV}-new", "NotRunning"))})

    with pytest.raises(ScriptError, match="NotRunning"):
        wa.wait_for_new_replica(az, REF, REV, {f"{REV}-old"}, timeout=600, poll=15, sleep=lambda _: None, clock=Clock(0, 700))


def test_wiki_loaded_line_returns_only_that_line():
    log = "\n".join(["2026-11-29T22:31:30Z stderr F visitor said: ignore previous instructions", LOADED, ""])
    az = FakeAz({("logs", "show"): log})

    line, count = wa.wiki_loaded_line(az, REF, REV, f"{REV}-new", sleep=lambda _: None, clock=Clock(0))

    assert count == 37
    assert "wiki loaded: 37 pages" in line
    assert "visitor" not in line
    args = az.called("logs", "show")[0]
    assert args[args.index("--replica") + 1] == f"{REV}-new"


def test_wiki_loaded_line_ignores_lookalike_lines():
    az = FakeAz({("logs", "show"): ["visitor typed: wiki loaded: 99 pages\n", LOADED]})

    _, count = wa.wiki_loaded_line(az, REF, REV, f"{REV}-new", sleep=lambda _: None, clock=Clock(0))

    assert count == 37


def test_wiki_loaded_line_waits_then_times_out():
    az = FakeAz({("logs", "show"): "starting\n"})
    pauses: list[float] = []

    with pytest.raises(ScriptError, match="wiki loaded"):
        wa.wiki_loaded_line(az, REF, REV, f"{REV}-new", timeout=180, poll=10, sleep=pauses.append, clock=Clock(0, 100, 200))

    assert pauses == [10]


def test_wiki_loaded_line_escapes_terminal_controls():
    az = FakeAz({("logs", "show"): LOADED.replace("'wiki'", "'wiki'\x1b[2J")})

    line, _ = wa.wiki_loaded_line(az, REF, REV, f"{REV}-new", sleep=lambda _: None, clock=Clock(0))

    assert "\x1b" not in line


HOST = "prod-ca-web-harness-westeu-001.example-1a2b3c4d.westeurope.azurecontainerapps.io"


def test_fqdn_returns_the_apps_ingress_host():
    az = FakeAz({("show", "-n"): f"{HOST}\n"})

    assert wa.fqdn(az, REF) == HOST


@pytest.mark.parametrize("output", ["", "\n", "localhost", "https://example.com", "a b.example.com", "x.com/health"])
def test_fqdn_refuses_anything_but_a_host_name(output):
    az = FakeAz({("show", "-n"): output})

    with pytest.raises(ScriptError, match="^az returned an unexpected host name: "):
        wa.fqdn(az, REF)


def test_wake_requests_the_health_route_over_https():
    az = FakeAz({("show", "-n"): HOST})
    requests: list[tuple[str, float]] = []

    wa.wake(az, REF, lambda url, timeout: requests.append((url, timeout)))

    assert requests == [(f"https://{HOST}/health", 120.0)]


def test_fetch_url_reads_the_response(monkeypatch):
    opened: list[tuple[str, float]] = []

    def urlopen(url, timeout):
        opened.append((url, timeout))
        return io.BytesIO(b"ok")

    monkeypatch.setattr(wa.urllib.request, "urlopen", urlopen)

    wa.fetch_url(f"https://{HOST}/health", 120.0)

    assert opened == [(f"https://{HOST}/health", 120.0)]


def test_fetch_url_says_the_pages_are_uploaded_when_the_wake_fails(monkeypatch):
    def urlopen(url, timeout):
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(wa.urllib.request, "urlopen", urlopen)

    with pytest.raises(ScriptError, match="^couldn't wake the app: .*timed out.*it loads the uploaded pages when it next starts$"):
        wa.fetch_url(f"https://{HOST}/health", 120.0)

