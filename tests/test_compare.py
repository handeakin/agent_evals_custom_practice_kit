"""Comparing runs, the CI gate, the shared metric table and LOG.md generation, on small fake results."""

from eval import compare, log, report
from eval.metrics import DIAGNOSES


def results(label, passes, stdev=0.02, **config):
    """A fake results file: passes = {case id: [answer correct per run]}."""
    records = [{"id": cid, "category": "order_total", "run": i + 1, "structured": {}, "calls": [],
                "case": {"evidence": []}, "tokens": 100, "input_tokens": 80, "output_tokens": 20,
                "reasoning_tokens": 5, "llm_calls": 2,
                "scores": {"answer_correct": ok, "diagnosis": "ok" if ok else "bad_final_answer"}}
               for cid, runs in passes.items() for i, ok in enumerate(runs)]
    mean = sum(r["scores"]["answer_correct"] for r in records) / len(records)
    summary = {"answer_correct_mean": mean, "answer_correct_stdev": stdev, "answer_correct_per_run": [mean],
               "by_category": {"order_total": mean}, "tools_correct": 1.0, "evidence_correct": 1.0,
               "trajectory_ok": 1.0, "answered": 1.0, "tool_errors_per_case": 0.0, "llm_calls_per_case": 2.0,
               "tokens_per_case": 100.0, "cost_per_correct_usd": None, "api_errors": 0, "errors": {},
               "flaky_cases": [], "diagnosis": {d: 0 for d in DIAGNOSES}}
    return {"config": {"label": label, "dataset": "dev", "model": "m", "max_steps": 10,
                       "temperature": 0.7, "prompt": "v1", "runs": 3, "time": "2026-12-12T10:00:00",
                       **config},
            "summary": summary, "records": records}


BEFORE = results("before", {"c1": [False] * 3, "c2": [True] * 3, "c3": [True] * 3})


def test_fixed_and_broken_by_majority():
    after = results("after", {"c1": [True, True, False], "c2": [True, False, False], "c3": [True] * 3})
    changes = report.case_changes(BEFORE, after)
    assert changes["fixed"] == ["c1"] and changes["broken"] == ["c2"]


def test_gate_passes_an_improvement():
    after = results("after", {"c1": [True] * 3, "c2": [True] * 3, "c3": [True] * 3})
    assert compare.gate(BEFORE, after) == []


def test_gate_fails_on_broken_case_and_big_drop():
    after = results("after", {"c1": [False] * 3, "c2": [False] * 3, "c3": [True] * 3})
    reasons = compare.gate(BEFORE, after)
    assert any("broke: c2" in r for r in reasons)
    assert any("dropped" in r for r in reasons)


def test_gate_fails_when_settings_differ():
    after = results("after", {"c1": [False] * 3, "c2": [True] * 3, "c3": [True] * 3}, model="other")
    assert any("comparable" in r for r in compare.gate(BEFORE, after))


def test_report_is_text_and_prints_nothing(capsys):
    text = compare.report(BEFORE, results("after", {"c1": [True] * 3, "c2": [True] * 3, "c3": [True] * 3}))
    assert "1 Answer correct" in text and "Fixed (1)" in text
    assert capsys.readouterr().out == ""


def test_metric_rows_handle_missing_keys():
    legacy_summary = {k: v for k, v in BEFORE["summary"].items() if k != "answered"}
    rows = dict(report.metric_rows(legacy_summary))
    assert rows["  Answered (returned an Answer)"] == "—"


def test_legacy_detection():
    assert not report.is_legacy(BEFORE)
    old = {**BEFORE, "records": [{k: v for k, v in r.items() if k != "structured"} for r in BEFORE["records"]]}
    assert report.is_legacy(old)


def test_log_update_is_idempotent_and_keeps_your_text(monkeypatch):
    runs = {"base": BEFORE, "v1": results("v1", {"c1": [True] * 3, "c2": [True] * 3, "c3": [True] * 3})}
    monkeypatch.setattr(log, "load_optional", lambda label: runs.get(label))
    plan = {"baseline": "base", "changes": [{"label": "v1", "before": "base", "change": "my change",
                                             "predict": "c1 gets fixed"}],
            "robustness": [], "final": {"dev": "v1"}}
    text = "# Log\nmy notes\n<!-- auto:changes -->\nold junk\n<!-- /auto -->\nmore notes\n<!-- auto:facts -->\n<!-- /auto -->\n"
    once = log.update(text, plan)
    assert "old junk" not in once and "my notes" in once and "more notes" in once
    assert "my change" in once and "c1 gets fixed" in once and "1 fixed / 0 broken" in once
    assert log.update(once, plan) == once


def test_references_from_plan():
    plan = {"changes": [{"label": "v1", "before": "base"}, {"label": "v2", "before": "v1"}]}
    assert report.references(plan) == {"v1": "base", "v2": "v1"}
