"""The calculator explains a bad expression to the model instead of failing opaquely."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from harness.adapters.tools.calculator import CalculatorTool
from harness.core.tools.registry import ToolRegistry
from harness.core.types import ToolCall


async def _dispatch(arguments: dict):
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    return await registry.dispatch(ToolCall(id="c1", name="calculator", arguments=arguments))


async def test_evaluates_an_expression():
    result = await _dispatch({"expression": "3 * (4 + 2)"})

    assert not result.is_error
    assert result.content == "18"


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("1 / 0", "division by zero"),
        ("2 +", "invalid syntax"),
        ("abs(-1)", "unsupported expression"),
        ("'a' * 3", "non-numeric constant"),
        # The C library words a float overflow: macOS, then glibc (CI).
        ("2.0 ** 10000", "Result too large|Numerical result out of range"),
    ],
)
async def test_a_bad_expression_is_explained_to_the_model(expression, reason):
    result = await _dispatch({"expression": expression})

    assert result.is_error
    assert result.content.startswith(f"Tool 'calculator' failed: cannot evaluate {expression!r}")
    assert re.search(reason, result.content)


@pytest.mark.parametrize("arguments", [{}, {"expression": ""}, {"expression": None}], ids=repr)
async def test_a_missing_expression_is_explained_to_the_model(arguments):
    result = await _dispatch(arguments)

    assert result.is_error
    assert "expression is required" in result.content


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("-5", "-5"), ("-(2 + 3)", "-5"), ("4 - -3", "7"), ("-2 ** 2", "-4")],
)
async def test_a_unary_minus_negates_what_follows_it(expression, expected):
    result = await _dispatch({"expression": expression})

    assert not result.is_error
    assert result.content == expected


# Python refuses to print an integer of more than 4,300 digits, and a power past that
# takes minutes inside the event loop (9 ** 9 ** 9): no integer result may pass 4,300.
@pytest.mark.parametrize(
    ("expression", "digits"),
    [("10 ** 4298", 4299), ("10 ** 4299", 4300), ("2 ** 14284", 4300), ("10 ** 4299 * 9", 4300)],
)
async def test_an_integer_of_up_to_4300_digits_is_returned(expression, digits):
    result = await _dispatch({"expression": expression})

    assert not result.is_error
    assert len(result.content) == digits


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 ** 1000000", "1"),
        ("0 ** 1000000", "0"),
        ("(-1) ** 1000001", "-1"),
        ("2 ** -2", "0.25"),
        ("2.5 ** 2", "6.25"),
    ],
)
async def test_a_power_with_a_small_result_is_computed_whatever_its_exponent(expression, expected):
    result = await _dispatch({"expression": expression})

    assert not result.is_error
    assert result.content == expected


@pytest.mark.parametrize(
    "expression",
    [
        "10 ** 4300",
        "2 ** 14285",
        "10 ** 4299 * 10",
        "10 ** 4299 + 10 ** 4299 * 9",
        "2 ** 10000000",
        "2 ** 10 ** 400",
    ],
)
async def test_an_integer_of_more_than_4300_digits_is_refused_with_a_sentence_for_the_model(
    expression,
):
    result = await _dispatch({"expression": expression})

    assert result.is_error
    assert result.content == (
        f"Tool 'calculator' failed: cannot evaluate {expression!r}: "
        "the result has more than 4300 digits"
    )


_SRC = Path(__file__).resolve().parents[2] / "src"
_NESTED_POWER = """
import asyncio
from harness.adapters.tools.calculator import CalculatorTool
from harness.core.tools.base import ToolError

try:
    asyncio.run(CalculatorTool().run({"expression": "9 ** 9 ** 9"}))
except ToolError as exc:
    print(exc)
"""


def test_a_power_too_big_to_compute_is_refused_at_once():
    # In a child process: computing 9 ** 387420489 takes minutes and cannot be interrupted
    # from inside, so a regression must time out here, not hang the suite.
    result = subprocess.run(
        [sys.executable, "-c", _NESTED_POWER],
        env={**os.environ, "PYTHONPATH": str(_SRC)},
        capture_output=True,
        text=True,
        timeout=20,
    )

    assert result.stdout.strip() == (
        "cannot evaluate '9 ** 9 ** 9': the result has more than 4300 digits"
    )
