"""Restart the Container App so it reloads the wiki, then check what it loaded.

An app that scaled to zero has no replica to restart: one request to /health wakes it, and the
replica that starts reads the new pages.

Every Azure call goes through the `az` CLI as an argument list (never a shell string), signed in
as the owner's `az login`. Names are checked before they're passed on, including the ones `az`
returns. Only the app's `wiki loaded: N pages` log line is ever read back and printed: other log
lines can carry visitors' data.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from _common import ScriptError, visible

Az = Callable[[list[str], float], str]
Fetch = Callable[[str, float], None]

_APP = re.compile(r"^(?!.*--)[a-z][a-z0-9-]{0,30}[a-z0-9]$")
_RESOURCE_GROUP = re.compile(r"^[-\w.()]{0,89}[-\w()]$", re.ASCII)
_K8S_NAME = re.compile(r"^[a-z0-9]([a-z0-9-]{0,251}[a-z0-9])?$")
_HOST_NAME = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}$")
_WIKI_LOADED = re.compile(r"harness\.adapters\.wiki\.pages: wiki loaded: (\d+) pages from ")
_CALL_TIMEOUT = 120.0
_WAKE_TIMEOUT = 120.0  # a cold start takes well under a minute


@dataclass(frozen=True)
class AppRef:
    app: str
    resource_group: str


def app_ref(app: str | None, resource_group: str | None) -> AppRef:
    """The app and resource group to restart, refused unless they're valid Azure names."""
    if not app:
        raise ScriptError("no Container App: set WIKI_PUSH_APP in .env or pass --app")
    if not resource_group:
        raise ScriptError(
            "no resource group: set WIKI_PUSH_RESOURCE_GROUP in .env or pass --resource-group"
        )
    if not _APP.match(app):
        raise ScriptError(f"WIKI_PUSH_APP {visible(app)!r} isn't a Container App name")
    if not _RESOURCE_GROUP.match(resource_group):
        raise ScriptError(
            f"WIKI_PUSH_RESOURCE_GROUP {visible(resource_group)!r} isn't a resource group name"
        )
    return AppRef(app=app, resource_group=resource_group)


def run_az(args: list[str], timeout: float) -> str:
    """`az <args>`'s output; a failure becomes one line naming the command and az's error."""
    what = "az " + " ".join(args[:3])
    try:
        result = subprocess.run(
            ["az", *args], capture_output=True, text=True, timeout=timeout, shell=False, check=False
        )
    except FileNotFoundError as exc:
        raise ScriptError("the Azure CLI (az) isn't installed or isn't on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise ScriptError(f"{what} timed out after {timeout:.0f} s") from exc
    if result.returncode != 0:
        lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
        reason = lines[0] if lines else f"exit code {result.returncode}"
        raise ScriptError(f"{what}: {visible(reason)}")
    return result.stdout


def _app_args(ref: AppRef) -> list[str]:
    return ["-n", ref.app, "-g", ref.resource_group]


def _az_json(az: Az, args: list[str]) -> Any:
    output = az([*args, "-o", "json"], _CALL_TIMEOUT)
    try:
        return json.loads(output)
    except ValueError as exc:
        raise ScriptError(f"az {' '.join(args[:3])} returned something that isn't JSON") from exc


def _checked_name(name: Any, what: str) -> str:
    if not isinstance(name, str) or not _K8S_NAME.match(name):
        raise ScriptError(f"az returned an unexpected {what} name: {visible(repr(name))}")
    return name


def active_revision(az: Az, ref: AppRef) -> str:
    """The app's one active revision (the app runs in single-revision mode)."""
    names = _az_json(
        az,
        ["containerapp", "revision", "list", *_app_args(ref), "--query", "[?properties.active].name"],
    )
    if not isinstance(names, list) or len(names) != 1:
        found = len(names) if isinstance(names, list) else "no list of"
        raise ScriptError(f"expected one active revision of {ref.app}, found {found}")
    return _checked_name(names[0], "revision")


def _replicas(az: Az, ref: AppRef, revision: str) -> list[tuple[str, str]]:
    items = _az_json(az, ["containerapp", "replica", "list", *_app_args(ref), "--revision", revision])
    if not isinstance(items, list):
        raise ScriptError("az containerapp replica list didn't return a list")
    replicas = []
    for item in items:
        if not isinstance(item, dict):
            raise ScriptError("az containerapp replica list returned an unexpected entry")
        name = _checked_name(item.get("name"), "replica")
        properties = item.get("properties")
        state = properties.get("runningState", "") if isinstance(properties, dict) else ""
        replicas.append((name, str(state)))
    return replicas


def fqdn(az: Az, ref: AppRef) -> str:
    """The app's public host name, refused unless it looks like one."""
    name = az(
        ["containerapp", "show", *_app_args(ref), "--query", "properties.configuration.ingress.fqdn", "-o", "tsv"],
        _CALL_TIMEOUT,
    ).strip()
    if not _HOST_NAME.match(name):
        raise ScriptError(f"az returned an unexpected host name: {visible(repr(name))}")
    return name


def fetch_url(url: str, timeout: float) -> None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            response.read()
    except OSError as exc:  # URLError, HTTPError and timeouts
        raise ScriptError(
            f"couldn't wake the app: {visible(str(exc))}; it loads the uploaded pages when it next starts"
        ) from exc


def wake(az: Az, ref: AppRef, fetch: Fetch) -> None:
    fetch(f"https://{fqdn(az, ref)}/health", _WAKE_TIMEOUT)


def replica_names(az: Az, ref: AppRef, revision: str) -> set[str]:
    return {name for name, _ in _replicas(az, ref, revision)}


def restart(az: Az, ref: AppRef, revision: str) -> None:
    az(["containerapp", "revision", "restart", *_app_args(ref), "--revision", revision, "-o", "none"], _CALL_TIMEOUT)


def wait_for_new_replica(
    az: Az,
    ref: AppRef,
    revision: str,
    before: set[str],
    timeout: float = 600,
    poll: float = 15,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """The first replica that wasn't there before the restart and is Running."""
    deadline = clock() + timeout
    while True:
        replicas = _replicas(az, ref, revision)
        for name, state in replicas:
            if name not in before and state == "Running":
                return name
        if clock() >= deadline:
            seen = ", ".join(f"{name} {visible(state)}" for name, state in replicas) or "no replicas"
            raise ScriptError(f"no new replica running after {timeout:.0f} s; saw: {seen}")
        sleep(poll)


def wiki_loaded_line(
    az: Az,
    ref: AppRef,
    revision: str,
    replica: str,
    timeout: float = 180,
    poll: float = 10,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[str, int]:
    """The replica's `wiki loaded: N pages` log line (safe to print) and N; nothing else."""
    deadline = clock() + timeout
    while True:
        log = az(
            [
                "containerapp", "logs", "show", *_app_args(ref), "--revision", revision,
                "--replica", replica, "--tail", "300", "--type", "console", "--format", "text",
            ],
            _CALL_TIMEOUT,
        )
        for line in reversed(log.splitlines()):
            match = _WIKI_LOADED.search(line)
            if match:
                return visible(line.strip()), int(match.group(1))
        if clock() >= deadline:
            raise ScriptError(f"{replica} didn't log 'wiki loaded' within {timeout:.0f} s")
        sleep(poll)
