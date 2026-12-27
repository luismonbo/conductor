"""config/targets/luismonbo-com.yaml, the target of the public chatbot, keeps its safety settings."""
from __future__ import annotations

from pathlib import Path

import pytest

from harness.config.targets import resolve_target_overrides

_TARGETS = Path(__file__).resolve().parents[2] / "config" / "targets"


@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        # Never the coding agent here: whoever chats would answer its edit approvals.
        ("agent", "website"),
        # No long-term memory shared between visitors, no tool names in their browsers.
        ("memory_tools_enabled", False),
        ("show_tool_details", False),
        # Every message is screened before the model sees it.
        ("input_guard_enabled", True),
    ],
)
def test_the_public_site_target_pins_its_safety_setting(setting, expected):
    overrides = resolve_target_overrides("luismonbo-com", base_dir=_TARGETS)

    assert overrides.get(setting) == expected
