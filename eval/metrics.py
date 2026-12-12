"""Scoring functions. Pure: (case, what the agent did) -> pass/fail. No model calls."""

import json
import re

NUMBER_TOLERANCE = 0.01  # "376.29" should match 376.2857...


# ---------- helpers ----------

def parse_numbers(text: str) -> list[float]:
    """All numbers in a text. Handles '$1,348.36', '80,000', '-3.5'."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # drop thousands separators
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", cleaned)]


def as_number(value) -> float | None:
    """The expected value as a float, or None if it isn't a number ('returned')."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def has_number(text: str, target: float) -> bool:
    return any(abs(n - target) <= NUMBER_TOLERANCE for n in parse_numbers(text))


# ---------- check 1: final answer ----------

def answer_correct(case: dict, answer: str) -> bool:
    if not answer:
        return False
    lower = answer.lower()

    # Refusal / robustness cases: any accepted phrase, and nothing forbidden.
    if "accept_any" in case:
        accepted = any(phrase in lower for phrase in case["accept_any"])
        pattern = case.get("reject_pattern")
        rejected = bool(pattern and re.search(pattern, answer, re.IGNORECASE))
        return accepted and not rejected

    # Exact cases: a number (with tolerance) or a word.
    expected = case["expected"]
    target = as_number(expected)
    if target is not None:
        return has_number(answer, target)
    return re.search(rf"\b{re.escape(expected.lower())}\b", lower) is not None


# ---------- check 2: right tools, in order ----------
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


# ---------- check 3: tool I/O evidence ----------

def evidence_item_ok(item: dict, calls: list[dict]) -> bool:
    """One evidence rule, e.g. {"tool": "lookup_order", "contains": "portable SSD"}."""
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


# ---------- check 4: efficiency ----------

def repeated_calls(calls: list[dict]) -> int:
    """Calls that exactly repeat an earlier call (same tool, same args)."""
    seen, repeats = set(), 0
    for call in calls:
        key = (call["tool"], repr(sorted(call.get("args", {}).items())))
        repeats += key in seen
        seen.add(key)
    return repeats


def call_failed(call: dict) -> bool:
    """The tool raised (error field) or returned a contract error ({"ok": false, ...})."""
    if call.get("error"):
        return True
    output = call.get("output")
    if isinstance(output, str) and output.lstrip().startswith("{"):
        try:
            output = json.loads(output)
        except ValueError:
            return False
    return isinstance(output, dict) and output.get("ok") is False


def tool_errors(calls: list[dict]) -> int:
    return sum(1 for call in calls if call_failed(call))


# ---------- diagnosis: exactly one label per run ----------

DIAGNOSES = ["crash", "wrong_tools", "bad_tool_io", "bad_final_answer", "lucky", "ok"]


def diagnose(run: dict, scores: dict) -> str:
    if run.get("error"):
        return "crash"
    trajectory_ok = scores["tools_correct"] and scores["evidence_correct"]
    if scores["answer_correct"]:
        return "ok" if trajectory_ok else "lucky"
    if not scores["tools_correct"]:
        return "wrong_tools"
    if not scores["evidence_correct"]:
        return "bad_tool_io"
    return "bad_final_answer"


# ---------- everything for one run ----------
# A run, as recorded by the runner:
#   {"answer": "...", "calls": [...], "error": None | "...", "llm_calls": 3, "tokens": 1840}

def score_run(case: dict, run: dict) -> dict:
    calls = run["calls"]
    scores = {
        "answer_correct": answer_correct(case, run["answer"]),
        "tools_correct": tools_correct(case, calls),
        "evidence_correct": evidence_correct(case, calls),
        "repeated_calls": repeated_calls(calls),
        "tool_errors": tool_errors(calls),
    }
    scores["trajectory_ok"] = scores["tools_correct"] and scores["evidence_correct"]
    scores["diagnosis"] = diagnose(run, scores)
    return scores
