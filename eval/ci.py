"""CI check for committed results. No model calls, no API key.

For each new or changed results file:
  1. Fresh?  its code/dataset fingerprints must match the repo (else: re-run the eval).
  2. Gate:   compare it with its reference run (eval.compare gate rules).
The reference is the change's "before" in experiments.yaml, otherwise --default-reference.
The baseline has nothing earlier to compare with, and legacy files (made before structured
answers) are kept for history only: neither is gated or checked for freshness.

    python -m eval.ci results/gemma-v2-structured.json --default-reference gemma-v1-contract
    python -m eval.ci --all          # every results file named in experiments.yaml
"""

import argparse
import json
import sys
from pathlib import Path

from eval.compare import gate, report
from eval.fingerprint import code_hash, dataset_hash
from eval.report import RESULTS, is_legacy, load_optional, load_plan, references


def freshness(config: dict) -> list[str]:
    """Why the results don't match the repo any more. Empty = fresh."""
    problems = []
    if config.get("code_hash") != code_hash():
        problems.append("agent/ or db/ changed since this eval ran")
    if config.get("dataset_hash") != dataset_hash(config["dataset"]):
        problems.append(f"dataset '{config['dataset']}' changed since this eval ran")
    return problems


def check(path: Path, plan: dict, default_ref: str | None) -> tuple[bool, str]:
    """(passed, markdown report) for one results file."""
    data = json.loads(path.read_text())
    label = data["config"]["label"]
    lines = [f"### `{label}`"]

    if is_legacy(data):
        lines.append("- ⚠️ legacy (made before structured answers): kept for history, not checked")
        return True, "\n".join(lines)

    stale = freshness(data["config"])
    lines.append(f"- Fresh: ❌ {'; '.join(stale)}. Re-run: python -m eval.main --label {label} ..."
                 if stale else "- Fresh: ✅ matches the current code and dataset")
    passed = not stale

    refs = references(plan)
    if label == plan.get("baseline") and label not in refs:
        lines.append("- Gate: ⚠️ skipped (the baseline: nothing earlier to compare with)")
        return passed, "\n".join(lines)
    ref = refs.get(label) or default_ref
    before = load_optional(ref) if ref and ref != label else None
    if before is None:
        lines.append(f"- Gate: ⚠️ skipped ({'no reference' if not ref or ref == label else f'results/{ref}.json not committed'})")
        return passed, "\n".join(lines)

    reasons = gate(before, data)
    source = "experiments.yaml" if label in refs else "default"
    lines.append(f"- Gate vs `{ref}` ({source}): " + ("❌ FAIL" if reasons else "✅ PASS"))
    lines += [f"  - {r}" for r in reasons]
    lines += ["", "<details><summary>Comparison</summary>", "", "```", report(before, data), "```", "", "</details>"]
    return passed and not reasons, "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="results files to check (e.g. the ones a PR adds)")
    parser.add_argument("--all", action="store_true", help="check every results file named in experiments.yaml")
    parser.add_argument("--default-reference", help="reference label for runs not in experiments.yaml")
    parser.add_argument("--report", help="also write the markdown report to this file")
    args = parser.parse_args()

    missing = [f for f in args.files if not Path(f).exists()]
    if missing:
        have = ", ".join(sorted(p.name for p in RESULTS.glob("*.json"))) or "none"
        raise SystemExit(f"Not found: {', '.join(missing)}\nResults files: {have}\n"
                         "Run the eval first: python -m eval.main --label <label> ...")
    plan = load_plan()
    files = [Path(f) for f in args.files if f.endswith(".json")]
    if args.all:
        labels = [plan.get("baseline")] + [c["label"] for c in plan["changes"]]
        files += [RESULTS / f"{label}.json" for label in labels if label]
    files = [f for f in dict.fromkeys(files)
             if f.exists() and not f.name.startswith("smoke") and ".before-" not in f.name]

    if files:
        results = [check(f, plan, args.default_reference) for f in files]
        passed = all(ok for ok, _ in results)
        body = "\n\n".join(text for _, text in results)
    else:
        passed, body = True, "No new or changed results files to check."
    text = f"## Eval results check: {'✅ PASS' if passed else '❌ FAIL'}\n\n{body}\n"

    print(text)
    if args.report:
        Path(args.report).write_text(text)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
