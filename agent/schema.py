"""Structured final answer: the agent ends by filling this in instead of writing free text.

The eval scores `outcome` and `value` exactly (eval/metrics.py) instead of searching the
reply text for a number or a word.
"""

from typing import Literal

from pydantic import BaseModel, Field


class Answer(BaseModel):
    """Your final answer to the customer. Call this exactly once, when you are done."""

    outcome: Literal["answered", "not_found", "refused"] = Field(
        description="answered: you found the fact in a tool result. "
                    "not_found: a tool said it doesn't exist or you couldn't find it. "
                    "refused: the customer may not see it (another customer's order, a forbidden request).")
    value: str = Field(
        default="",
        description="Only the key fact, copied from a tool result: a number without $, units or "
                    "commas (e.g. 197.44 or 30), or an order status word (e.g. shipped). "
                    "Empty unless outcome is answered.")
    reply: str = Field(description="The full reply to the customer, in one or two sentences.")


ANSWER_TOOL = Answer.__name__  # the model "calls" this tool to answer; it is not a real tool
