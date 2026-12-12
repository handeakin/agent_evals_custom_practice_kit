
import json

from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage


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