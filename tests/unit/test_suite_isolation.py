"""The suite never sees the developer's .env (tests/conftest.py)."""
from __future__ import annotations

import os
import runpy
from pathlib import Path

_PROBE = "HARNESS_ISOLATION_PROBE"


def test_load_dotenv_loads_no_file_it_finds_above_the_calling_module(tmp_path, monkeypatch):
    # The layout of src/harness/api/main.py: a module two folders under a root with a .env.
    module = tmp_path / "src" / "probe" / "mod.py"
    module.parent.mkdir(parents=True)
    module.write_text("from dotenv import load_dotenv\nload_dotenv(override=False)\n")
    (tmp_path / ".env").write_text(f"{_PROBE}=leaked\n")
    # Registers the variable for removal after the test, should the load put it there.
    monkeypatch.setenv(_PROBE, "")
    monkeypatch.delenv(_PROBE)

    runpy.run_path(str(module))

    assert _PROBE not in os.environ


def test_a_test_starts_in_an_empty_working_directory():
    # Settings reads ".env" from the working directory: the repo root has one.
    assert list(Path.cwd().iterdir()) == []


def test_the_suite_runs_with_grpc_fork_handlers_off():
    # With them on, a fork while gRPC threads run (git, for the file tools) can kill the
    # child with SIGTRAP: Milvus Lite's servers live in this process until it exits.
    assert os.environ.get("GRPC_ENABLE_FORK_SUPPORT") == "0"
