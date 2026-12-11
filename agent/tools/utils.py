
import ast
import json
import operator
import re
from langchain.tools import tool
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage



def _safe_math(node):
    """Calculates + - * / on numbers without Python's built-in eval function. Not part of the exercise."""
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.USub: operator.neg}
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in ops:
        return ops[type(node.op)](_safe_math(node.left), _safe_math(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
        return ops[type(node.op)](_safe_math(node.operand))
    raise ValueError("unsupported expression")

@tool
def calculator(expression: str) -> float:
    """Calculate arithmetic with + - * / and parentheses, e.g. "2 * 94.02 * (1 + 0.05)".
    Write numbers without thousands separators: 1250, not 1,250."""
    if not re.fullmatch(r"[\d.+\-*/() ]+", expression) or "**" in expression:
        raise InvalidInput("Use only digits, '.', + - * / and parentheses. Write 1250, not 1,250.")
    # Only digits and + - * / ( ) can reach eval, and no ** (huge powers could hang).
    return round(eval(expression, {"__builtins__": {}}), 4)

class NotFound(Exception):
    """The thing asked for doesn't exist. An expected outcome, not a broken tool."""


class InvalidInput(Exception):
    """The arguments were wrong. The model should fix them and try again."""


# Exception class -> contract error type. Anything else becomes "unavailable".
ERROR_TYPES = {NotFound: "not_found", InvalidInput: "invalid_input"}
# What the model should do for each type. The wrapper adds it as "hint".
HINTS = {
    "not_found": "Tell the user it was not found. Do not guess a value.",
    "invalid_input": "Fix the arguments and call the tool again (once).",
    "unavailable": "Tell the user the information is unavailable right now.",
}

# =============================================================================
# THE CONTRACT: one function decides the shape of every tool result.
# =============================================================================
def to_contract(run):
    """Run a tool (a zero-argument function) and return the contract dict. Never raises."""
    try:
        return {"ok": True, "data": run()}
    except Exception as e:
        kind = next((t for cls, t in ERROR_TYPES.items() if isinstance(e, cls)), "unavailable")
        return {"ok": False, "error": {"type": kind, "message": str(e), "hint": HINTS[kind]}}


def parse_content(content):
    """LangChain turns a tool's return value into JSON text. Get the value back."""
    try:
        return json.loads(content)
    except (TypeError, ValueError):
        return content

@wrap_tool_call
def tool_contract(request, handler):
    call = request.tool_call
    result = to_contract(lambda: parse_content(handler(request).content))
    # "not_found" is an expected outcome, so it is NOT flagged as an
    # error. Only real failures get status="error", which the tool_errors metric counts.
    failed = not result["ok"] and result["error"]["type"] != "not_found"
    return ToolMessage(content=json.dumps(result), tool_call_id=call["id"],
                       name=call["name"], status="error" if failed else "success")