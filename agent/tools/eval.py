
import ast
from langchain.tools import tool

from agent.tools.utils import _safe_math


@tool
def evaluate(expression: str) -> str:
    """Evaluates an expression."""
    for ch in expression:
        if ch not in "0123456789.+-*/() ":
            raise ValueError(f"invalid character {ch!r} in expression")
    return str(_safe_math(ast.parse(expression, mode="eval").body))

