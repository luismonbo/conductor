"""Importing the Milvus store turns gRPC's fork handlers off before gRPC loads.

Milvus Lite runs its gRPC server inside the process that opens the store, and with
gRPC's fork handlers on, a fork while those threads work (the coding agent's `git`)
can kill the child with SIGTRAP. gRPC reads the setting as pymilvus loads it, so a
later assignment has no effect.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[2] / "src"

# Records GRPC_ENABLE_FORK_SUPPORT at the moment grpc is first imported.
_SPY = """
import builtins, os, sys
seen = {}
real_import = builtins.__import__
def spy(name, *args, **kwargs):
    if name == "grpc" and "grpc" not in sys.modules and "grpc" not in seen:
        seen["grpc"] = os.environ.get("GRPC_ENABLE_FORK_SUPPORT")
    return real_import(name, *args, **kwargs)
builtins.__import__ = spy
import harness.adapters.vectorstore.milvus_store
print(seen.get("grpc", "grpc never imported"))
"""


@pytest.mark.parametrize(
    ("already_set", "seen_by_grpc"),
    [(None, "0"), ("1", "1")],
    ids=["unset", "set-by-the-operator"],
)
def test_grpc_reads_fork_support_off_unless_the_operator_set_it(already_set, seen_by_grpc):
    env = {k: v for k, v in os.environ.items() if k != "GRPC_ENABLE_FORK_SUPPORT"}
    if already_set is not None:
        env["GRPC_ENABLE_FORK_SUPPORT"] = already_set

    result = subprocess.run(
        [sys.executable, "-c", _SPY],
        env={**env, "PYTHONPATH": str(_SRC)},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.stdout.strip() == seen_by_grpc, result.stderr[-2000:]
