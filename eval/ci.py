"""CI check for committed results: no model calls, no API key, standard library only.

For each new or changed results file:
  1. Fresh?  its code/dataset fingerprints must match the repo (else: re-run the eval).
  2. Gate:   compare it with its reference run (eval.compare --gate rules).
The reference is taken from LOG.md ("N | <before> -> <label>" in the auto:changes block),
otherwise --default-reference.

    python -m eval.ci results/gemma-v2-contract.json --default-reference gemma-v1-contract
    python -m eval.ci --all          # check every results file named in LOG.md
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

from eval.compare import check_config, print_cases, print_diagnosis, print_metrics
from eval.compare import gate as compare_gate
from eval.fingerprint import code_hash, dataset_hash
from eval.log import BLOCK, LOG, RESULTS, parse_cells, spec_lines


def references_from_log(log: Path) -> dict[str, str]:
    """after-label -> before-label, from the auto:changes spec lines in LOG.md."""
    refs = {}
    if not log.exists():
        return refs
    for m in BLOCK.finditer(log.read_text()):
        if m.group(2) != "changes":
            continue
        for line in spec_lines(m.group(3)):
            pos, _ = parse_cells(line)
            before, sep, after = (pos[1] if len(pos) > 1 else "").partition("->")
            if sep:
                refs[after.strip()] = before.strip()
    return refs


def baselines_from_log(log: Path) -> set[str]:
    """Labels LOG.md names as a baseline: the auto:baseline block, and changes rows without '->'."""
    labels = set()
    if not log.exists():
        return labels
    for m in BLOCK.finditer(log.read_text()):
        kind, spec = m.group(2), m.group(3)
        if kind == "baseline" and spec.strip():
            labels.add(spec.split()[0])
        elif kind == "changes":
            for line in spec_lines(spec):
                pos, _ = parse_cells(line)
                if len(pos) > 1 and "->" not in pos[1]:
                    labels.add(pos[1].strip())
    return labels


def freshness(config: dict) -> tuple[str, str]:
    """("ok" | "stale" | "unknown", message)"""
    saved_code, saved_data = config.get("code_hash"), config.get("dataset_hash")
    if saved_code is None:
        return "unknown", "no fingerprint (saved before fingerprints existed): can't verify it matches the code"
    problems = []
    if saved_code != code_hash():
        problems.append("agent/ or db/ changed since this eval ran")
    if saved_data is not None and saved_data != dataset_hash(config["dataset"]):
        problems.append(f"dataset '{config['dataset']}' changed since this eval ran")
    if problems:
        return "stale", "; ".join(problems) + f". Re-run: python -m eval.main --label {config['label']} ..."
    return "ok", "matches the current code and dataset"


def check(path: Path, refs: dict[str, str], default_ref: str | None,
          baselines: set[str] = frozenset()) -> tuple[bool, str]:
    """(passed, markdown report) for one results file."""
    data = json.loads(path.read_text())
    label = data["config"]["label"]
    lines = [f"### `{label}`"]
    passed = True

    status, message = freshness(data["config"])
    icon = {"ok": "✅", "stale": "❌", "unknown": "⚠️"}[status]
    lines.append(f"- Fresh: {icon} {message}")
    passed &= status != "stale"

    if label in baselines and label not in refs:
        # A baseline is the starting point: gating it against a later, better run always "fails".
        lines.append("- Gate: ⚠️ skipped (baseline in LOG.md: nothing earlier to compare with)")
        return passed, "\n".join(lines)

    ref = refs.get(label) or default_ref
    ref_path = RESULTS / f"{ref}.json" if ref else None
    if not ref or ref == label or not ref_path.exists():
        why = "no reference" if not ref else ("is its own reference" if ref == label
                                              else f"results/{ref}.json not committed")
        lines.append(f"- Gate: ⚠️ skipped ({why})")
        return passed, "\n".join(lines)

    before = json.loads(ref_path.read_text())
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        comparable = check_config(before, data)
        print_metrics(before, data)
        print_diagnosis(before, data)
        broken = print_cases(before, data, show_all=False)
    reasons = compare_gate(before, data, broken, comparable)
    source = "LOG.md" if label in refs else "default"
    if reasons:
        lines.append(f"- Gate vs `{ref}` ({source}): ❌ FAIL")
        lines += [f"  - {r}" for r in reasons]
        passed = False
    else:
        lines.append(f"- Gate vs `{ref}` ({source}): ✅ PASS")
    lines += ["", "<details><summary>Comparison</summary>", "", "```", out.getvalue().strip(), "```",
              "", "</details>"]
    return passed, "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="results files to check (e.g. the ones a PR adds)")
    parser.add_argument("--all", action="store_true", help="check every results file named in LOG.md")
    parser.add_argument("--default-reference", help="reference label for files not in LOG.md")
    parser.add_argument("--report", help="also write the markdown report to this file")
    args = parser.parse_args()

    refs = references_from_log(LOG)
    missing = [f for f in args.files if not Path(f).exists()]
    if missing:
        have = ", ".join(sorted(p.name for p in RESULTS.glob("*.json"))) or "none"
        raise SystemExit(f"Not found: {', '.join(missing)}\nResults files: {have}\n"
                         "Run the eval first: python -m eval.main --label <label> ...")
    files = [Path(f) for f in args.files if f.endswith(".json")]
    if args.all:
        files += [RESULTS / f"{label}.json" for label in refs if (RESULTS / f"{label}.json").exists()]
    files = [f for f in dict.fromkeys(files) if f.exists()
             and not f.name.startswith("smoke") and ".before-" not in f.name]

    if not files:
        report = "No new or changed results files to check."
        passed = True
    else:
        baselines = baselines_from_log(LOG)
        results = [check(f, refs, args.default_reference, baselines) for f in files]
        passed = all(ok for ok, _ in results)
        report = "\n\n".join(text for _, text in results)
    report = f"## Eval results check: {'✅ PASS' if passed else '❌ FAIL'}\n\n{report}\n"

    print(report)
    if args.report:
        Path(args.report).write_text(report)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
