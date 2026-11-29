"""Safe, vectorized evaluation of declarative mathematical expressions.

Only arithmetic, named state/parameter variables, and an explicit allow-list
of NumPy mathematical functions are accepted.  Attribute access, indexing,
comprehensions, imports, lambdas, and arbitrary Python code are rejected.
"""

from __future__ import annotations

import ast
import math
from typing import Any, Mapping

import numpy as np


_FUNCTIONS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "log": np.log, "log10": np.log10,
    "sqrt": np.sqrt, "abs": np.abs,
    "minimum": np.minimum, "maximum": np.maximum,
    "floor": np.floor, "ceil": np.ceil,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b,
    ast.Mod: lambda a, b: a % b,
}
_UNARY = {ast.UAdd: lambda a: +a, ast.USub: lambda a: -a}


class ExpressionError(ValueError):
    """Raised when an equation is invalid or uses a forbidden construct."""


def _evaluate(node: ast.AST, names: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, names)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in names:
            return names[node.id]
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise ExpressionError(f"Unknown symbol: {node.id}")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](
            _evaluate(node.left, names), _evaluate(node.right, names)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand, names))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        function = _FUNCTIONS.get(node.func.id)
        if function is None or node.keywords:
            raise ExpressionError("Only approved mathematical functions are allowed.")
        return function(*[_evaluate(arg, names) for arg in node.args])
    raise ExpressionError(
        f"Unsupported expression construct: {type(node).__name__}"
    )


def compile_expression(expression: str, allowed_names: set[str]):
    """Validate once and return a vectorized evaluator for one expression."""
    if not isinstance(expression, str) or not expression.strip():
        raise ExpressionError("Every equation must be a non-empty expression.")
    if len(expression) > 512:
        raise ExpressionError("Equation is too long (maximum 512 characters).")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"Invalid equation syntax: {exc.msg}") from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > 128:
        raise ExpressionError("Equation is too complex (maximum 128 syntax nodes).")
    for node in nodes:
        if isinstance(node, ast.Name):
            if node.id not in allowed_names | set(_FUNCTIONS) | set(_CONSTANTS):
                raise ExpressionError(f"Unknown symbol: {node.id}")
        elif isinstance(node, (ast.Expression, ast.Load, ast.Constant,
                               ast.BinOp, ast.UnaryOp, ast.Call, *_BINARY.keys(),
                               *_UNARY.keys())):
            continue
        else:
            raise ExpressionError(
                f"Forbidden syntax in equation: {type(node).__name__}"
            )

    def evaluate(values: Mapping[str, Any]):
        try:
            result = _evaluate(tree, values)
            array = np.asarray(result, dtype=float)
            if not np.all(np.isfinite(array)):
                raise ExpressionError("Equation produced NaN or infinite values.")
            return array
        except (FloatingPointError, OverflowError, ZeroDivisionError, ValueError) as exc:
            if isinstance(exc, ExpressionError):
                raise
            raise ExpressionError(f"Equation evaluation failed: {exc}") from exc

    return evaluate
