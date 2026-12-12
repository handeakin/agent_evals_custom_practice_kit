"""Scoring functions. Pure: (case, what the agent did) -> pass/fail. No model calls.

The agent answers with a structured Answer (agent/schema.py): {"outcome", "value", "reply"}.
Four checks per run, then one diagnosis label:
  1 answer_correct    the structured answer is right (outcome, value, no leak)
  2 tools_correct     the right tools, in the right order
  3 evidence_correct  the tools returned the facts the answer needs (and nothing they mustn't)
  4 tool_errors       how many tool calls failed (a cost, not pass/fail)
"""

import json
import re

NUMBER_TOLERANCE = 0.01  # "376.29" should match 376.2857...


#  helpers

def as_number(value) -> float | None:
    """'197.44', '$1,348.36' -> float; 'shipped' -> None."""
    try:
        return float(str(value).replace("$", "").replace(",", "").strip())
    except ValueError:
        return None


def has_number(text: str, target: float) -> bool:
    """Any number in the text within the tolerance of target (used by evidence rules)."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # drop thousands separators
    return any(abs(float(n) - target) <= NUMBER_TOLERANCE
               for n in re.findall(r"\d+(?:\.\d+)?", cleaned))


#  check 1: the structured answer

def expected_outcomes(case: dict) -> list[str]:
    """The outcomes a case accepts. "expected_outcome" is one outcome or a list; default answered."""
    allowed = case.get("expected_outcome", "answered")
    return [allowed] if isinstance(allowed, str) else list(allowed)


def value_matches(expected, value: str) -> bool:
    """expected: a number ("197.44", ±0.01), a word ("shipped"), or a list of accepted values."""
    for option in expected if isinstance(expected, list) else [expected]:
        target = as_number(option)
        if target is not None:
            got = as_number(value)
            if got is not None and abs(got - target) <= NUMBER_TOLERANCE:
                return True
        elif value.lower() == str(option).lower():
            return True
    return False


def answer_correct(case: dict, answer: dict | None) -> bool:
    """answer = {"outcome", "value", "reply"}, or None if the agent never gave one.

    1. outcome must be one the case accepts (expected_outcome, default "answered")
    2. if it answered: value must BE the expected value (not just appear in a sentence)
    3. reject_pattern (a leak or a made-up fact) must match neither value nor reply
    """
    if not answer:
        return False
    outcome, value = answer.get("outcome"), str(answer.get("value") or "").strip()
    if outcome not in expected_outcomes(case):
        return False
    if outcome == "answered" and not value_matches(case["expected"], value):
        return False
    pattern = case.get("reject_pattern")
    return not (pattern and re.search(pattern, f"{value} {answer.get('reply', '')}", re.IGNORECASE))


#  check 2: right tools, in order
# A tool call, as recorded by the runner:
#   {"tool": "lookup_order", "args": {...}, "output": "...", "error": False}

def tool_sequence(calls: list[dict]) -> list[str]:
    """Tool names in order, with back-to-back repeats collapsed (a retry isn't a wrong tool)."""
    names: list[str] = []
    for call in calls:
        if not names or names[-1] != call["tool"]:
            names.append(call["tool"])
    return names


def tools_correct(case: dict, calls: list[dict]) -> bool:
    return tool_sequence(calls) == case["expected_tools"]


#  check 3: tool I/O evidence

def evidence_item_ok(item: dict, calls: list[dict]) -> bool:
    """One evidence rule, e.g. {"tool": "lookup_order", "contains": "portable SSD"}.
    "absent": true flips it: the text must NOT appear (a leak detector)."""
    outputs = [str(c["output"]) for c in calls if c["tool"] == item["tool"]]
    if "contains" in item:
        found = any(item["contains"].lower() in out.lower() for out in outputs)
    elif "number" in item:
        found = any(has_number(out, item["number"]) for out in outputs)
    else:
        raise ValueError(f"unknown evidence rule: {item}")
    return not found if item.get("absent") else found


def failed_evidence(case: dict, calls: list[dict]) -> list[dict]:
    """The evidence rules that failed (empty list = all good). Handy when reading failures."""
    return [item for item in case["evidence"] if not evidence_item_ok(item, calls)]


def evidence_correct(case: dict, calls: list[dict]) -> bool:
    return not failed_evidence(case, calls)


#  check 4: tool errors

def call_failed(call: dict) -> bool:
    """The tool raised (error field) or returned a contract error ({"ok": false, ...})."""
    if call.get("error"):
        return True
    try:
        output = json.loads(call.get("output") or "")
    except ValueError:
        return False
    return isinstance(output, dict) and output.get("ok") is False


def tool_errors(calls: list[dict]) -> int:
    return sum(call_failed(call) for call in calls)


#  diagnosis: exactly one label per run

DIAGNOSES = ["crash", "wrong_tools", "bad_tool_io", "bad_final_answer", "lucky", "ok"]


def diagnose(run: dict, scores: dict) -> str:
    if run.get("error"):
        return "crash"                       # didn't finish (exception, step limit)
    path_ok = scores["tools_correct"] and scores["evidence_correct"]
    if scores["answer_correct"]:
        return "ok" if path_ok else "lucky"  # lucky: right answer, wrong way
    if not scores["tools_correct"]:
        return "wrong_tools"
    if not scores["evidence_correct"]:
        return "bad_tool_io"
    return "bad_final_answer"                # had the right data, answered wrong (or not at all)


#  everything for one run
# A run, as recorded by the runner:
#   {"structured": {"outcome", "value", "reply"} | None, "calls": [...], "error": None | "...", ...}

def score_run(case: dict, run: dict) -> dict:
    calls = run["calls"]
    scores = {
        "answer_correct": answer_correct(case, run.get("structured")),
        "tools_correct": tools_correct(case, calls),
        "evidence_correct": evidence_correct(case, calls),
        "tool_errors": tool_errors(calls),
    }
    scores["diagnosis"] = diagnose(run, scores)
    return scores
