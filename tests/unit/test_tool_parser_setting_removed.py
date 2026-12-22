"""The prompted tool-call parser is gone, and with it the setting that chose it.

A leftover HARNESS_TOOL_PARSER line (the setting's old default was written into
.env.example) must not stop startup: Settings ignores variables it does not know.
"""
from __future__ import annotations

from harness.config.settings import Settings


def test_a_leftover_tool_parser_line_in_dotenv_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_API_KEY", "test-key")
    dotenv = tmp_path / ".env"
    dotenv.write_text("HARNESS_TOOL_PARSER=prompted\n")

    settings = Settings(_env_file=dotenv)

    assert not hasattr(settings, "tool_parser")
