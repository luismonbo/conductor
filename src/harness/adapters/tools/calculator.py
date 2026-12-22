"""Calculator tool: deterministic, no network — ideal for testing the loop and
for giving a small model an easy, reliable first tool to call."""
from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from typing import Any

from harness.core.tools.base import ToolError
from harness.core.types import ToolSpec

# Python refuses to print an integer of more than 4,300 digits, and a power past that
# takes minutes of CPU inside the event loop (9 ** 9 ** 9 is 9 ** 387420489), so no
# integer result may pass it.
_MAX_DIGITS = 4300
_INT_LIMIT = 10**_MAX_DIGITS


def _too_large() -> ValueError:
    return ValueError(f"the result has more than {_MAX_DIGITS} digits")


def _power(base: float, exponent: float) -> float:
    if isinstance(base, int) and isinstance(exponent, int) and exponent > 0 and abs(base) > 1:
        # The digits of base ** exponent, worked out before computing it; an estimate at
        # the edge is settled by the exact check on the result.
        try:
            digits = exponent * math.log10(abs(base))
        except OverflowError:  # an exponent beyond any float
            raise _too_large() from None
        if digits > _MAX_DIGITS:
            raise _too_large()
    return operator.pow(base, exponent)


# Maps an AST operator node type to the function that evaluates it. The values
# are unary or binary numeric callables; the broad Callable signature keeps the
# table heterogeneous while letting mypy see the lookups as callable.
_OPS: dict[type[ast.operator | ast.unaryop], Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: _power,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def _checked(value: float) -> float:
    if isinstance(value, int) and abs(value) >= _INT_LIMIT:
        raise _too_large()
    return value


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("non-numeric constant")
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _checked(_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _checked(_OPS[type(node.op)](_safe_eval(node.operand)))
    raise ValueError("unsupported expression")


class CalculatorTool:
    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="calculator",
            description="Evaluate a basic arithmetic expression and return the result.",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression, e.g. '3 * (4 + 2)'",
                    }
                },
                "required": ["expression"],
            },
            read_only=True,
        )

    async def run(self, arguments: dict[str, Any]) -> str:
        expr = arguments.get("expression")
        if not isinstance(expr, str) or not expr.strip():
            raise ToolError("expression is required, e.g. '3 * (4 + 2)'")
        try:
            return str(_safe_eval(ast.parse(expr, mode="eval").body))
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
            # The model wrote the expression, so it can fix it: say what was wrong.
            raise ToolError(f"cannot evaluate {expr!r}: {exc}") from exc
