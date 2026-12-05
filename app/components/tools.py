"""External tools the router can call.

A tool is anything that answers part of a query more reliably or cheaply
than an LLM. Tools are registered in ``TOOL_REGISTRY`` under the name that
``GraphNode.tool_name`` refers to.

The one built-in tool is a calculator. LLMs make arithmetic mistakes, and a
calculator costs nothing and takes microseconds, so the router sends
arithmetic to it and lets the model write the sentence around the result.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Callable, Dict, Optional, Protocol


class ToolError(Exception):
    """Raised when a tool cannot handle its input."""


class Tool(Protocol):
    """Interface every tool must implement."""

    name: str
    description: str

    def can_handle(self, text: str) -> bool:
        """Return True if this tool can do something useful with the query."""
        ...

    def run(self, tool_input: str) -> str:
        """Run the tool on the query and return its output as text."""
        ...


# --------------------------------------------------------------------------- #
# Safe arithmetic
# --------------------------------------------------------------------------- #

# The calculator never uses eval(). It parses the expression into a syntax
# tree and only accepts the operations listed here.
_BINARY_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: Dict[type, Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}

#: Limits that stop "9 ** 9 ** 9" style inputs from hanging the server.
_MAX_EXPONENT = 100
_MAX_POWER_BASE = 1_000_000


def safe_eval(expression: str) -> float:
    """Evaluate an arithmetic expression such as ``"(17 * 23) + sqrt(16)"``."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"Not a valid arithmetic expression: {expression!r}") from exc
    try:
        value = _eval_node(tree.body)
    except ZeroDivisionError as exc:
        raise ToolError("Division by zero") from exc
    except OverflowError as exc:
        raise ToolError("Result is too large") from exc
    if isinstance(value, complex):
        raise ToolError("Result is not a real number")
    return value


def _eval_node(node: ast.AST) -> Any:
    """Recursively evaluate one node of the syntax tree."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and (
            abs(right) > _MAX_EXPONENT or abs(left) > _MAX_POWER_BASE
        ):
            raise ToolError("Power is too large to compute")
        return _BINARY_OPS[type(node.op)](left, right)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sqrt"
        and len(node.args) == 1
        and not node.keywords
    ):
        value = _eval_node(node.args[0])
        if value < 0:
            raise ToolError("Cannot take the square root of a negative number")
        return math.sqrt(value)
    raise ToolError("Unsupported expression")


# --------------------------------------------------------------------------- #
# Calculator tool
# --------------------------------------------------------------------------- #

_NUMBER = r"(\d+(?:\.\d+)?)"

#: The query must show some intent to calculate. This stops things like
#: "24/7 support" or a date from being treated as sums.
_MATH_CUE = re.compile(
    r"\b(calculate|compute|evaluate|solve|what is|what's|how much is|equals?|times|plus|minus"
    r"|multiplied by|divided by|squared|cubed|square root|power of)\b"
    r"|=|%\s*of|\d\s*[+*/^×÷]\s*\d",
    re.IGNORECASE,
)

#: Word forms rewritten to symbols, in order.
_REWRITES = [
    (re.compile(r"(?<=\d),(?=\d{3}\b)"), ""),  # 1,000 -> 1000
    (re.compile(_NUMBER + r"\s*%\s*of\s*" + _NUMBER), r"(\1 / 100 * \2)"),  # 15% of 240
    (re.compile(r"square root of\s*" + _NUMBER), r"sqrt(\1)"),
    (re.compile(_NUMBER + r"\s*squared"), r"(\1 ** 2)"),
    (re.compile(_NUMBER + r"\s*cubed"), r"(\1 ** 3)"),
    (re.compile(r"\b(multiplied by|times)\b"), "*"),
    (re.compile(r"\bdivided by\b"), "/"),
    (re.compile(r"\bplus\b"), "+"),
    (re.compile(r"\bminus\b"), "-"),
    (re.compile(r"\b(to the power of|raised to the power of|raised to)\b"), "**"),
    (re.compile(r"(?<=\d)\s*[x×]\s*(?=\d)"), " * "),
    (re.compile(r"÷"), "/"),
    (re.compile(r"\^"), "**"),
]

#: A run of characters that could form an expression.
_CANDIDATE = re.compile(r"(?:sqrt\(|[0-9.()+\-*/\s])+")
#: Things that look like arithmetic but are not: dates and "24/7".
_NOT_MATH = re.compile(r"\d{1,4}\s*[/-]\s*\d{1,2}\s*[/-]\s*\d{1,4}|24\s*/\s*7")
#: A real operator: + * / sqrt, or a minus with spaces around it ("10 - 4").
#: A bare "5-10" is treated as a range, not a subtraction.
_HAS_OPERATOR = re.compile(r"[+*/]|sqrt\(|\d\s+-\s+[\d(]")


def _format_number(value: float) -> str:
    """Show whole numbers without a decimal point and trim long fractions."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    return f"{value:.10g}"


class CalculatorTool:
    """Finds an arithmetic expression in a query and evaluates it exactly."""

    name: str = "calculator"
    description: str = "Evaluates arithmetic: + - * / powers, square roots and percentages."

    def extract_expression(self, text: str) -> Optional[str]:
        """Return the arithmetic expression in the text, or ``None``."""
        if not _MATH_CUE.search(text):
            return None

        normalised = text.lower()
        for pattern, replacement in _REWRITES:
            normalised = pattern.sub(replacement, normalised)

        for match in _CANDIDATE.finditer(normalised):
            candidate = re.sub(r"\s+", " ", match.group()).strip(" .")
            if not candidate or _NOT_MATH.fullmatch(candidate):
                continue
            if not _HAS_OPERATOR.search(candidate):
                continue
            # Try as written, then without stray brackets picked up from prose.
            for attempt in (candidate, candidate.strip("() ")):
                try:
                    safe_eval(attempt)
                except ToolError:
                    continue
                return attempt
        return None

    def can_handle(self, text: str) -> bool:
        return self.extract_expression(text) is not None

    def run(self, tool_input: str) -> str:
        """Return a line such as ``"17 * 23 = 391"``."""
        expression = self.extract_expression(tool_input)
        if expression is None:
            raise ToolError("No arithmetic expression found in the query")
        return f"{expression} = {_format_number(safe_eval(expression))}"


#: name -> tool instance.
TOOL_REGISTRY: Dict[str, Tool] = {CalculatorTool.name: CalculatorTool()}


def get_tool(name: str) -> Tool:
    """Look up a registered tool, or raise ``KeyError`` with a clear message."""
    if name not in TOOL_REGISTRY:
        raise KeyError(f"unknown tool {name!r}. Registered tools: {sorted(TOOL_REGISTRY)}")
    return TOOL_REGISTRY[name]
