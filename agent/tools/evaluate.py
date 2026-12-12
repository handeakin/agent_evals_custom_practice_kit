import ast
import operator
import re

from langchain.tools import tool

from agent.tools.utils import InvalidInput

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _safe_math(node):
    """+ - * / on numbers, by walking the parsed expression. No Python eval()."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_safe_math(node.left), _safe_math(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_safe_math(node.operand))
    raise ValueError("unsupported expression")


@tool
def evaluate(expression: str) -> float:
    """Calculate arithmetic with + - * / and parentheses, e.g. "2 * 94.02 * (1 + 0.05)".
    Write numbers without thousands separators: 1250, not 1,250."""
    if not re.fullmatch(r"[\d.+\-*/() ]+", expression) or "**" in expression:
        raise InvalidInput("Use only digits, '.', + - * / and parentheses. Write 1250, not 1,250.")
    return round(_safe_math(ast.parse(expression.strip(), mode="eval").body), 4)
