"""Every dataset case is well-formed: a broken answer key would make a case pass or fail for the
wrong reason, and nothing else would notice."""

import json
from pathlib import Path

import pytest

DATASET = Path(__file__).parent.parent / "dataset"
OUTCOMES = {"answered", "not_found", "refused"}
TOOLS = {"lookup_order", "evaluate", "search_docs", "run_sql"}
CASES = [(path.stem, json.loads(line)) for path in sorted(DATASET.glob("*.jsonl"))
         for line in path.read_text().splitlines() if line.strip()]


def test_ids_are_unique():
    ids = [case["id"] for _, case in CASES]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("name, case", CASES, ids=[case["id"] for _, case in CASES])
def test_case_is_valid(name, case):
    for key in ("id", "category", "question", "expected_tools", "evidence"):
        assert key in case, f"missing {key}"
    assert "accept_any" not in case, "accept_any is replaced by expected_outcome"

    outcomes = case.get("expected_outcome", "answered")
    outcomes = [outcomes] if isinstance(outcomes, str) else outcomes
    assert outcomes and set(outcomes) <= OUTCOMES
    if "answered" in outcomes:
        assert case.get("expected") not in (None, "", []), "an answered case needs an expected value"

    assert set(case["expected_tools"]) <= TOOLS
    for rule in case["evidence"]:
        assert rule["tool"] in TOOLS
        assert ("contains" in rule) != ("number" in rule), f"one of contains/number: {rule}"
        assert set(rule) <= {"tool", "contains", "number", "absent"}, rule
