"""Shared by main / compare / log / ci / trajectory: loading results, the experiment plan,
and ONE definition of the headline metrics and how each is formatted.

Add or remove a metric here (METRICS) and every report follows.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

from eval.metrics import call_failed, failed_evidence

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
PLAN = ROOT / "experiments.yaml"


#  loading

def results_path(label: str) -> Path:
    """'baseline' -> results/baseline.json. A path to a .json file also works."""
    return Path(label) if label.endswith(".json") else RESULTS / f"{label}.json"


def load(label: str) -> dict:
    path = results_path(label)
    if not path.exists():
        raise SystemExit(f"No results file {path}. Run: python -m eval.main --label {label} ...")
    return json.loads(path.read_text())


def load_optional(label: str | None) -> dict | None:
    """Like load, but None if there's no label or the eval hasn't been run yet."""
    return load(label) if label and results_path(label).exists() else None


def is_legacy(data: dict) -> bool:
    """Made before structured answers: scored on free text, no fingerprints. Kept for history;
    never re-scored, re-run or checked for freshness."""
    return any("structured" not in r for r in data["records"])


def load_plan() -> dict:
    """experiments.yaml: the baseline, the changes (before -> after), robustness runs, final."""
    import yaml  # only the commands that read the plan need PyYAML

    plan = yaml.safe_load(PLAN.read_text()) if PLAN.exists() else None
    plan = plan or {}
    for key in ("changes", "robustness"):
        plan[key] = plan.get(key) or []
    plan["final"] = plan.get("final") or {}
    return plan


def references(plan: dict) -> dict[str, str]:
    """after-label -> before-label, from the changes in the plan."""
    return {c["label"]: c["before"] for c in plan["changes"] if c.get("before")}


#  formatting

def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def money(x) -> str:
    """Cost per 1k (cases or correct answers)."""
    return "n/a" if x is None else f"${1000 * x:.3f}"


def accuracy(s: dict) -> str:
    return f"{pct(s['answer_correct_mean'])} ± {pct(s['answer_correct_stdev'])}"


def arrow(a, b) -> str:
    """58.0% → 98.8% (+40.7)"""
    if a is None or b is None:
        return f"{pct(a)} → {pct(b)}"
    return f"{pct(a)} → {pct(b)} ({100 * (b - a):+.1f})"


#  the headline metrics: one table for every report
# (summary key, name, kind). kind decides formatting: rate = %, num = 2 decimals, int, money.

METRICS = [
    ("answer_correct_mean", "1 Answer correct", "accuracy"),
    ("tools_correct", "2 Right tools", "rate"),
    ("evidence_correct", "3 Tool I/O evidence", "rate"),
    ("trajectory_ok", "  Trajectory OK", "rate"),
    ("tool_errors_per_case", "4 Tool errors / case", "num"),
    ("answered", "  Answered (returned an Answer)", "rate"),
    ("llm_calls_per_case", "  LLM calls / case", "num"),
    ("tokens_per_case", "  Tokens / case", "int"),
    ("cost_per_correct_usd", "  Cost / 1k correct", "money"),
]


def fmt(s: dict, key: str, kind: str) -> str:
    if kind == "accuracy":
        return accuracy(s)
    value = s.get(key)  # legacy files lack newer keys (e.g. "answered")
    if value is None:
        return "—"
    return {"rate": pct, "money": money, "num": "{:.2f}".format, "int": "{:.0f}".format}[kind](value)


def delta(sa: dict, sb: dict, key: str, kind: str) -> str:
    a, b = sa.get(key), sb.get(key)
    if a is None or b is None:
        return ""
    if kind in ("accuracy", "rate"):
        return f"{100 * (b - a):+.1f} pts"
    if kind == "money":
        return f"{100 * (b - a) / a:+.0f}%" if a else ""
    return f"{b - a:+.2f}" if kind == "num" else f"{b - a:+.0f}"


def metric_rows(s: dict) -> list[tuple[str, str]]:
    """[(name, formatted value)] for one summary, with the per-category accuracy after check 1."""
    rows = []
    for key, name, kind in METRICS:
        rows.append((name, fmt(s, key, kind)))
        if key == "answer_correct_mean":
            rows += [(f"    {cat}", pct(v)) for cat, v in s["by_category"].items()]
    return rows


def noise_verdict(sa: dict, sb: dict) -> tuple[float, str]:
    """(change in accuracy, verdict). A change no bigger than the run-to-run stdev is noise."""
    noise = max(sa["answer_correct_stdev"], sb["answer_correct_stdev"])
    change = sb["answer_correct_mean"] - sa["answer_correct_mean"]
    return change, ("within noise" if abs(change) <= noise else "> stdev")


#  per case

def per_case(data: dict) -> dict:
    """case id -> {"pass": fraction of runs with a correct answer, "diagnoses": [...], "category"}"""
    runs = defaultdict(list)
    for r in data["records"]:
        runs[r["id"]].append(r)
    return {cid: {"pass": sum(r["scores"]["answer_correct"] for r in rs) / len(rs),
                  "diagnoses": [r["scores"]["diagnosis"] for r in sorted(rs, key=lambda r: r["run"])],
                  "category": rs[0]["category"]}
            for cid, rs in runs.items()}


def case_changes(a: dict, b: dict) -> dict[str, list[str]]:
    """fixed / broken (a case passes when its answer was right in most runs), moved (diagnoses
    changed without flipping pass/fail), and only_one (cases in only one of the runs)."""
    ca, cb = per_case(a), per_case(b)
    shared = sorted(set(ca) & set(cb))
    fixed = [c for c in shared if ca[c]["pass"] <= 0.5 < cb[c]["pass"]]
    broken = [c for c in shared if cb[c]["pass"] <= 0.5 < ca[c]["pass"]]
    moved = [c for c in shared if c not in fixed + broken and ca[c]["diagnoses"] != cb[c]["diagnoses"]]
    return {"fixed": fixed, "broken": broken, "moved": moved, "only_one": sorted(set(ca) ^ set(cb))}


def ok_tokens_same_cases(a: dict, b: dict) -> dict | None:
    """Tokens per run, only `ok` runs of cases that were ok in both. The fair cost comparison:
    the same questions, both answered correctly (crashed runs are cheap and would skew it)."""
    ok = [{r["id"] for r in d["records"] if r["scores"]["diagnosis"] == "ok"} for d in (a, b)]
    both = ok[0] & ok[1]
    if not both:
        return None
    out = {"cases": len(both)}
    for name, d in (("before", a), ("after", b)):
        rs = [r for r in d["records"] if r["id"] in both and r["scores"]["diagnosis"] == "ok"]
        avg = {k: sum(r.get(k, 0) for r in rs) / len(rs)
               for k in ("tokens", "input_tokens", "output_tokens", "reasoning_tokens", "llm_calls")}
        avg["input_per_call"] = avg["input_tokens"] / avg["llm_calls"] if avg["llm_calls"] else 0
        out[name] = avg
    return out


def leaks(data: dict) -> int:
    """Runs where a tool returned data it must not have (a failed "absent" evidence rule)."""
    return sum(any(item.get("absent") for item in failed_evidence(r["case"], r["calls"]))
               for r in data["records"])


def failed_tools(data: dict) -> str:
    """'search_docs not_found: 27': which tools failed, and how (raised = an exception)."""
    counts = Counter()
    for rec in data["records"]:
        for call in rec["calls"]:
            if call_failed(call):
                try:
                    kind = json.loads(call["output"])["error"]["type"]
                except (TypeError, ValueError, KeyError):
                    kind = "raised"
                counts[f"{call['tool']} {kind}"] += 1
    return ", ".join(f"{k}: {n}" for k, n in counts.most_common()) or "none"
