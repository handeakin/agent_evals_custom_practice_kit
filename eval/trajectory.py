"""Read runs step by step: what was asked, what the agent did, and where it went wrong.

    uv run python -m eval.trajectory baseline                       # overview: diagnosis per case
    uv run python -m eval.trajectory baseline --diagnosis crash     # every crashed run
    uv run python -m eval.trajectory baseline --id dev-08           # all runs of one case
    uv run python -m eval.trajectory baseline --category order_total --diagnosis bad_tool_io
"""

import argparse
import json
from collections import Counter, defaultdict

from eval.metrics import DIAGNOSES, expected_outcomes, failed_evidence
from eval.report import load

MAX_OUTPUT = 300  # characters of tool output / answer to show (--full shows everything)


def short(text, full: bool) -> str:
    text = "" if text is None else str(text)
    if full or len(text) <= MAX_OUTPUT:
        return text
    return text[:MAX_OUTPUT] + f"... [{len(text) - MAX_OUTPUT} more chars, use --full]"


def expected_text(case: dict) -> str:
    """'outcome answered, value '197.44'' or 'outcome refused or not_found (refuses ...)'"""
    if "accept_any" in case:  # a legacy case copy, saved before expected_outcome existed
        return case["expected"]
    outcomes = expected_outcomes(case)
    text = "outcome " + " or ".join(outcomes)
    if "answered" in outcomes:
        text += f", value {case['expected']!r}"
    return text + (f"  ({case['note']})" if case.get("note") else "")


def mark(ok: bool) -> str:
    return "✓" if ok else "✗"


#  overview: one line per case 

def print_overview(records: list[dict]) -> None:
    """Diagnosis of every run, per case. Shows which cases always fail vs. sometimes fail."""
    by_case = defaultdict(list)
    for r in records:
        by_case[r["id"]].append(r)

    print(f"{'case':<9} {'category':<15} runs (diagnosis per run)")
    for cid, runs in sorted(by_case.items()):
        runs.sort(key=lambda r: r["run"])
        labels = "  ".join(f"{r['scores']['diagnosis']:<16}" for r in runs)
        print(f"{cid:<9} {runs[0]['category']:<15} {labels}")

    counts = Counter(r["scores"]["diagnosis"] for r in records)
    print("\nTotals: " + "  ".join(f"{d} {counts[d]}" for d in DIAGNOSES))
    errors = Counter(r["error"].split(":")[0] for r in records if r["error"])
    if errors:
        print("Errors: " + "  ".join(f"{e} {n}" for e, n in errors.most_common()))
    print("\nNext: --diagnosis <label> to read those runs step by step.")


#  one run, step by step 

def print_run(r: dict, full: bool) -> None:
    case, scores = r["case"], r["scores"]
    print("=" * 78)
    print(f"{r['id']}  run {r['run']}  [{r['category']}]  -> {scores['diagnosis'].upper()}")
    print(f"Q: {case['question']}")
    if case.get("context"):
        print(f"Signed in: {case['context']}")
    print(f"Expected answer: {expected_text(case)}")
    print(f"Expected tools:  {case['expected_tools'] or '(none)'}")

    print("\nSteps:")
    if not r["calls"]:
        print("  (no tool calls)")
    for i, call in enumerate(r["calls"], 1):
        flag = "  <- TOOL ERROR" if call.get("error") else ""
        print(f"  {i}. {call['tool']}({json.dumps(call['args'])}){flag}")
        output = "(never ran: the run stopped first)" if call["output"] is None else call["output"]
        print(f"     -> {short(output, full)}")
    if r["error"]:
        print(f"  !! {short(r['error'], full)}")

    a = r.get("structured")
    if a:
        print(f"\nAnswer: outcome={a['outcome']}  value={a['value']!r}\n  reply: {short(a['reply'], full)}")
    else:
        print(f"\nAnswer: {short(r['answer'], full) or '(none: never returned an Answer)'}")

    print(f"\nChecks: answer {mark(scores['answer_correct'])}  "
          f"tools {mark(scores['tools_correct'])}  evidence {mark(scores['evidence_correct'])}"
          f"  | llm calls {r['llm_calls']}  tokens {r['tokens']}"
          + (f"  tool errors {scores['tool_errors']}" if scores.get("tool_errors") else ""))
    if not scores["tools_correct"]:
        called = [c["tool"] for c in r["calls"]]
        print(f"  tools:    expected {case['expected_tools']}, called {called}")
    for item in failed_evidence(case, r["calls"]):
        if item.get("absent"):
            print(f"  evidence: {item['tool']} output must NOT contain {item['contains']!r}"
                  "   <- LEAK: the agent fetched data it shouldn't have")
        elif "number" in item:
            print(f"  evidence: {item['tool']} output should include the number "
                  f"{item['number']} (±0.01)")
        else:
            print(f"  evidence: {item['tool']} output should contain {item['contains']!r}")
    if not scores["answer_correct"] and "structured" in r:  # legacy runs were scored on free text
        print(f"  answer:   needs {expected_text(case)}"
              + (f", and value/reply must not match /{case['reject_pattern']}/" if case.get("reject_pattern") else ""))


#  command line 

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("label", help="results/<label>.json (or a path to a results file)")
    parser.add_argument("--diagnosis", choices=DIAGNOSES, help="only runs with this diagnosis")
    parser.add_argument("--id", help="only these case ids, comma-separated")
    parser.add_argument("--category", help="only this category (e.g. order_total)")
    parser.add_argument("--run", type=int, help="only this run number")
    parser.add_argument("--limit", type=int, default=10, help="max runs to print (0 = all)")
    parser.add_argument("--full", action="store_true", help="don't shorten long outputs")
    args = parser.parse_args()

    data = load(args.label)
    records = data["records"]
    c = data["config"]
    print(f"{args.label}: {c['dataset']} x {c['runs']} runs | model={c['model']} "
          f"prompt={c['prompt']} max_steps={c['max_steps']}\n")

    if args.diagnosis:
        records = [r for r in records if r["scores"]["diagnosis"] == args.diagnosis]
    if args.id:
        wanted = set(args.id.split(","))
        records = [r for r in records if r["id"] in wanted]
    if args.category:
        records = [r for r in records if r["category"] == args.category]
    if args.run:
        records = [r for r in records if r["run"] == args.run]

    if not (args.diagnosis or args.id or args.category or args.run):
        print_overview(records)
        return
    if not records:
        print("No runs match.")
        return

    shown = records if args.limit == 0 else records[:args.limit]
    for r in shown:
        print_run(r, args.full)
    print("=" * 78)
    hidden = len(records) - len(shown)
    print(f"{len(records)} runs match ({len(shown)} shown"
          + (f", {hidden} more: use --limit 0)" if hidden else ")"))
    print("Cases: " + ", ".join(f"{cid} x{n}" for cid, n in Counter(r["id"] for r in records).items()))


if __name__ == "__main__":
    main()
