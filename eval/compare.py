"""Compare two eval runs: did the change help, what did it fix, and what did it break?

    uv run python -m eval.compare baseline v1-strict-ids
    uv run python -m eval.compare baseline v1-strict-ids --all-cases   # every case, not just changes
    uv run python -m eval.compare baseline v1-strict-ids --gate        # exit 1 on a regression (CI)

Every function here returns text or data and prints nothing, so eval.ci can reuse them.
"""

import argparse

from eval.metrics import DIAGNOSES
from eval.report import METRICS, case_changes, delta, fmt, is_legacy, load, noise_verdict, pct, per_case

# Settings that must match for a comparison to mean anything. (prompt is what you usually change.)
MUST_MATCH = ["dataset", "model", "max_steps", "temperature"]


def config_problems(a: dict, b: dict) -> list[str]:
    """Reasons the two runs aren't comparable. Empty = comparable."""
    problems = [f"{key} differs: {a['config'].get(key)} -> {b['config'].get(key)}"
                f"   (this comparison measures that change too)"
                for key in MUST_MATCH if a["config"].get(key) != b["config"].get(key)]
    problems += [f"{d['config']['label']} has {d['summary']['api_errors']} API-error runs: its numbers "
                 "are too low. Rerun with --retry-api-errors first."
                 for d in (a, b) if d["summary"].get("api_errors")]
    return problems


def header_lines(a: dict, b: dict) -> list[str]:
    lines = [f"{name}  {d['config']['label']:<20} prompt={d['config']['prompt']}  "
             f"model={d['config']['model']}  {d['config']['time']}"
             for name, d in (("before:", a), ("after: ", b))]
    problems = config_problems(a, b)
    lines += [f"!! {p}" for p in problems] or [f"Settings match ({', '.join(MUST_MATCH)})."]
    if is_legacy(a) != is_legacy(b):
        lines.append("note: only one run has structured answers (the other is legacy, scored on free "
                     "text), so the answer-correct change mixes the agent and the scoring.")
    return lines


def metric_lines(a: dict, b: dict) -> list[str]:
    sa, sb = a["summary"], b["summary"]
    la, lb = a["config"]["label"], b["config"]["label"]
    width = max(14, len(la), len(lb))
    _, verdict = noise_verdict(sa, sb)
    lines = [f"{'':<32}{la:>{width}}  {lb:>{width}}   change"]
    for key, name, kind in METRICS:
        note = f"  {verdict}" if key == "answer_correct_mean" else ""
        lines.append(f"{name:<32}{fmt(sa, key, kind):>{width}}  {fmt(sb, key, kind):>{width}}   "
                     f"{delta(sa, sb, key, kind)}{note}")
        if key == "answer_correct_mean":
            for cat in sorted(set(sa["by_category"]) | set(sb["by_category"])):
                va, vb = sa["by_category"].get(cat), sb["by_category"].get(cat)
                change = "" if va is None or vb is None else f"{100 * (vb - va):+.1f} pts"
                lines.append(f"{'    ' + cat:<32}{pct(va):>{width}}  {pct(vb):>{width}}   {change}")
    return lines


def diagnosis_lines(a: dict, b: dict) -> list[str]:
    da, db = a["summary"]["diagnosis"], b["summary"]["diagnosis"]
    lines = ["Diagnosis (runs):"]
    lines += [f"    {d:<17}{da.get(d, 0):>4} -> {db.get(d, 0):<4} {db.get(d, 0) - da.get(d, 0):+d}"
              for d in DIAGNOSES if da.get(d, 0) or db.get(d, 0)]
    ea, eb = a["summary"].get("errors", {}), b["summary"].get("errors", {})
    if ea or eb:
        lines.append("Errors:   " + "  ".join(f"{e} {ea.get(e, 0)} -> {eb.get(e, 0)}"
                                              for e in sorted(set(ea) | set(eb))))
    return lines


def case_lines(a: dict, b: dict, changes: dict, show_all: bool) -> list[str]:
    ca, cb = per_case(a), per_case(b)

    def line(c):
        return (f"    {c:<9}{ca[c]['category']:<15}{pct(ca[c]['pass']):>7} -> {pct(cb[c]['pass']):<7}"
                f" {' '.join(ca[c]['diagnoses'])}  ->  {' '.join(cb[c]['diagnoses'])}")

    fixed, broken, moved = changes["fixed"], changes["broken"], changes["moved"]
    lines = [f"!! Cases in only one run (ignored): {changes['only_one']}"] if changes["only_one"] else []
    lines.append(f"Fixed ({len(fixed)}): failing in most runs before, passing in most runs after")
    lines += [line(c) for c in fixed]
    lines.append(f"Broken ({len(broken)}): passing before, failing after   <- check these before keeping the change")
    lines += [line(c) for c in broken]
    if show_all:
        lines.append(f"Other cases whose diagnoses changed ({len(moved)}):")
        lines += [line(c) for c in moved]
    elif moved:
        lines.append(f"({len(moved)} more cases changed diagnosis without flipping pass/fail: --all-cases)")
    lines.append(f"\nNet: {len(fixed)} fixed, {len(broken)} broken"
                 + ("   (a fix that breaks other cases is not a free win)" if broken else ""))
    if fixed or broken:
        lines.append(f"Read them: python -m eval.trajectory {b['config']['label']} --id {','.join(fixed + broken)}")
    return lines


def report(a: dict, b: dict, show_all: bool = False) -> str:
    """The whole comparison as text."""
    changes = case_changes(a, b)
    sections = [header_lines(a, b), metric_lines(a, b), diagnosis_lines(a, b),
                case_lines(a, b, changes, show_all)]
    return "\n\n".join("\n".join(s) for s in sections)


def gate(a: dict, b: dict) -> list[str]:
    """Reasons to fail CI. Empty list = the change is safe to keep."""
    reasons = []
    if config_problems(a, b):
        reasons.append("the runs aren't comparable (settings differ or API errors), see the !! lines")
    broken = case_changes(a, b)["broken"]
    if broken:
        reasons.append(f"{len(broken)} case(s) broke: {', '.join(broken)}")
    sa, sb = a["summary"], b["summary"]
    change, verdict = noise_verdict(sa, sb)
    if change < 0 and verdict != "within noise":
        noise = max(sa["answer_correct_stdev"], sb["answer_correct_stdev"])
        reasons.append(f"answer correct dropped {-100 * change:.1f} pts, more than the noise ({100 * noise:.1f})")
    return reasons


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
    print(report(a, b, args.all_cases))
    if args.gate:
        reasons = gate(a, b)
        print("\nGATE: " + ("PASS" if not reasons else "FAIL\n  - " + "\n  - ".join(reasons)))
        if reasons:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
