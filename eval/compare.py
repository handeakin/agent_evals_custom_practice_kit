"""Compare two eval runs: did the change help, what did it fix, and what did it break?

    uv run python -m eval.compare baseline v1-strict-ids
    uv run python -m eval.compare baseline v1-strict-ids --all-cases   # every case, not just changes
"""

import argparse
from collections import defaultdict

from eval.metrics import DIAGNOSES
from eval.trajectory import load

# Settings that must match for a comparison to mean anything. (prompt is what you usually change.)
MUST_MATCH = ["dataset", "model", "max_steps", "temperature"]


# ---------- 1. are these two runs comparable? ----------

def check_config(a: dict, b: dict) -> bool:
    ok = True
    for key in MUST_MATCH:
        if a["config"].get(key) != b["config"].get(key):
            print(f"!! {key} differs: {a['config'].get(key)} -> {b['config'].get(key)}"
                  "   (this comparison measures that change too)")
            ok = False
    for data in (a, b):
        if data["summary"].get("api_errors"):
            print(f"!! {data['config']['label']} has {data['summary']['api_errors']} API-error runs:"
                  " its numbers are too low. Rerun with --retry-api-errors first.")
            ok = False
    return ok


# ---------- 2. headline numbers ----------

def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def delta_pct(a, b) -> str:
    if a is None or b is None:
        return ""
    return f"{100 * (b - a):+.1f} pts"


def print_metrics(a: dict, b: dict) -> None:
    sa, sb = a["summary"], b["summary"]
    noise = max(sa["answer_correct_stdev"], sb["answer_correct_stdev"])
    change = sb["answer_correct_mean"] - sa["answer_correct_mean"]
    verdict = ("within noise (smaller than the run-to-run stdev)" if abs(change) <= noise
               else "bigger than the run-to-run stdev")

    rows = [
        ("1 Answer correct",
         f"{pct(sa['answer_correct_mean'])} ± {pct(sa['answer_correct_stdev'])}",
         f"{pct(sb['answer_correct_mean'])} ± {pct(sb['answer_correct_stdev'])}",
         f"{delta_pct(sa['answer_correct_mean'], sb['answer_correct_mean'])}  {verdict}"),
    ]
    for cat in sorted(set(sa["by_category"]) | set(sb["by_category"])):
        va, vb = sa["by_category"].get(cat), sb["by_category"].get(cat)
        rows.append((f"    {cat}", pct(va), pct(vb), delta_pct(va, vb)))
    for key, name in [("tools_correct", "2 Right tools"), ("evidence_correct", "3 Tool I/O evidence"),
                      ("trajectory_ok", "  Trajectory OK")]:
        rows.append((name, pct(sa[key]), pct(sb[key]), delta_pct(sa[key], sb[key])))
    for key, name, fmt in [("repeated_calls_per_case", "4 Repeated calls / case", "{:.2f}"),
                           ("tool_errors_per_case", "  Tool errors / case", "{:.2f}"),
                           ("llm_calls_per_case", "  LLM calls / case", "{:.2f}"),
                           ("tokens_per_case", "  Tokens / case", "{:.0f}")]:
        rows.append((name, fmt.format(sa[key]), fmt.format(sb[key]),
                     f"{sb[key] - sa[key]:+.2f}" if "calls" in key or "errors" in key
                     else f"{sb[key] - sa[key]:+.0f}"))
    ca, cb = sa.get("cost_per_correct_usd"), sb.get("cost_per_correct_usd")
    rows.append(("  Cost / 1k correct",
                 "—" if ca is None else f"${1000 * ca:.3f}",
                 "—" if cb is None else f"${1000 * cb:.3f}",
                 "" if ca is None or cb is None else f"{100 * (cb - ca) / ca:+.0f}%"))

    la, lb = a["config"]["label"], b["config"]["label"]
    width = max(14, len(la), len(lb))
    print(f"\n{'':<26}{la:>{width}}  {lb:>{width}}   change")
    for name, va, vb, d in rows:
        print(f"{name:<26}{va:>{width}}  {vb:>{width}}   {d}")


# ---------- 3. diagnosis moves ----------

def print_diagnosis(a: dict, b: dict) -> None:
    da, db = a["summary"]["diagnosis"], b["summary"]["diagnosis"]
    print("\nDiagnosis (runs):")
    for d in DIAGNOSES:
        if da.get(d, 0) or db.get(d, 0):
            print(f"    {d:<17}{da.get(d, 0):>4} -> {db.get(d, 0):<4} {db.get(d, 0) - da.get(d, 0):+d}")
    ea, eb = a["summary"].get("errors", {}), b["summary"].get("errors", {})
    if ea or eb:
        print("Errors:   " + "  ".join(f"{e} {ea.get(e, 0)} -> {eb.get(e, 0)}"
                                      for e in sorted(set(ea) | set(eb))))


# ---------- 4. fixed and broken cases ----------

def per_case(data: dict) -> dict:
    """case id -> {"pass": fraction of runs with a correct answer, "diagnoses": [...]}"""
    runs = defaultdict(list)
    for r in data["records"]:
        runs[r["id"]].append(r)
    return {cid: {"pass": sum(r["scores"]["answer_correct"] for r in rs) / len(rs),
                  "diagnoses": [r["scores"]["diagnosis"] for r in sorted(rs, key=lambda r: r["run"])],
                  "category": rs[0]["category"]}
            for cid, rs in runs.items()}


def print_cases(a: dict, b: dict, show_all: bool) -> None:
    ca, cb = per_case(a), per_case(b)
    shared = sorted(set(ca) & set(cb))
    if set(ca) ^ set(cb):
        print(f"\n!! Cases in only one run (ignored): {sorted(set(ca) ^ set(cb))}")

    # A case "passes" when the answer was right in a majority of its runs.
    fixed = [c for c in shared if ca[c]["pass"] <= 0.5 < cb[c]["pass"]]
    broken = [c for c in shared if cb[c]["pass"] <= 0.5 < ca[c]["pass"]]
    moved = [c for c in shared if c not in fixed and c not in broken
             and ca[c]["diagnoses"] != cb[c]["diagnoses"]]

    def line(c):
        return (f"    {c:<9}{ca[c]['category']:<15}{pct(ca[c]['pass']):>7} -> {pct(cb[c]['pass']):<7}"
                f" {' '.join(ca[c]['diagnoses'])}  ->  {' '.join(cb[c]['diagnoses'])}")

    print(f"\nFixed ({len(fixed)}): failing in most runs before, passing in most runs after")
    for c in fixed:
        print(line(c))
    print(f"Broken ({len(broken)}): passing before, failing after   <- check these before keeping the change")
    for c in broken:
        print(line(c))
    if show_all:
        print(f"Other cases whose diagnoses changed ({len(moved)}):")
        for c in moved:
            print(line(c))
    elif moved:
        print(f"({len(moved)} more cases changed diagnosis without flipping pass/fail: --all-cases)")

    print(f"\nNet: {len(fixed)} fixed, {len(broken)} broken"
          + ("" if not broken else "   (a fix that breaks other cases is not a free win)"))
    if fixed or broken:
        ids = ",".join(fixed + broken)
        print(f"Read them: python -m eval.trajectory {b['config']['label']} --id {ids}")
    return broken


# ---------- gate: pass/fail for CI ----------

def gate(a: dict, b: dict, broken: list[str], comparable: bool) -> list[str]:
    """Reasons to fail. Empty list = the change is safe to keep."""
    sa, sb = a["summary"], b["summary"]
    noise = max(sa["answer_correct_stdev"], sb["answer_correct_stdev"])
    drop = sa["answer_correct_mean"] - sb["answer_correct_mean"]
    reasons = []
    if not comparable:
        reasons.append("the runs aren't comparable (settings differ or API errors), see the !! lines")
    if broken:
        reasons.append(f"{len(broken)} case(s) broke: {', '.join(broken)}")
    if drop > noise:
        reasons.append(f"answer correct dropped {100 * drop:.1f} pts, more than the noise ({100 * noise:.1f})")
    return reasons


# ---------- command line ----------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before", help="results/<label>.json of the earlier run (e.g. baseline)")
    parser.add_argument("after", help="results/<label>.json of the run with your change")
    parser.add_argument("--all-cases", action="store_true",
                        help="also list cases whose diagnoses changed but didn't flip pass/fail")
    parser.add_argument("--gate", action="store_true",
                        help="exit with code 1 if a case broke, accuracy dropped beyond noise, "
                             "or the runs aren't comparable (for CI)")
    args = parser.parse_args()

    a, b = load(args.before), load(args.after)
    ca, cb = a["config"], b["config"]
    print(f"before: {ca['label']:<20} prompt={ca['prompt']}  model={ca['model']}  {ca['time']}")
    print(f"after:  {cb['label']:<20} prompt={cb['prompt']}  model={cb['model']}  {cb['time']}")
    comparable = check_config(a, b)
    if comparable:
        print("Settings match (dataset, model, max_steps, temperature).")

    print_metrics(a, b)
    print_diagnosis(a, b)
    broken = print_cases(a, b, args.all_cases)

    if args.gate:
        reasons = gate(a, b, broken, comparable)
        print("\nGATE: " + ("PASS" if not reasons else "FAIL\n  - " + "\n  - ".join(reasons)))
        if reasons:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
