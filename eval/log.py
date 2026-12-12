"""Fill the tables in LOG.md from experiments.yaml + results/*.json. Your own writing stays.

    uv run python -m eval.log              # update LOG.md
    uv run python -m eval.log --dry-run    # print the new LOG.md instead of writing it

LOG.md has generated blocks; everything between the markers is replaced on every run:

    <!-- auto:changes -->
    ...generated...
    <!-- /auto -->

Kinds: baseline, changes, facts, robustness, final. What goes in them (which runs, your
change / targets / prediction / notes) lives in experiments.yaml, not in LOG.md.
"""

import argparse
import re
from collections import Counter
from pathlib import Path

from eval.metrics import DIAGNOSES
from eval.report import (ROOT, accuracy, arrow, case_changes, failed_tools, leaks, load_optional,
                         load_plan, metric_rows, money, noise_verdict, ok_tokens_same_cases, pct)

LOG = ROOT / "LOG.md"
BLOCK = re.compile(r"(<!-- auto:(\w+) -->\n)(.*?)(<!-- /auto -->)", re.DOTALL)
NOT_RUN = "_(not run yet)_"
MINE = "✍️"  # a cell for you to fill in experiments.yaml


def table(header: list[str], rows: list[list[str]]) -> str:
    return ("| " + " | ".join(header) + " |\n|" + "|".join("---" for _ in header) + "|\n"
            + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows))


def config_line(d: dict) -> str:
    c, s = d["config"], d["summary"]
    warn = f" · **⚠ {s['api_errors']} API errors: rerun with --retry-api-errors**" if s["api_errors"] else ""
    return (f"_`{c['label']}` · {c['dataset']} × {c['runs']} runs · prompt {c['prompt']} · "
            f"{c['model']} · {c['time'][:16].replace('T', ' ')} · {s['api_errors']} API errors_{warn}")


def pairs(plan: dict) -> list[tuple[int, dict, dict, dict]]:
    """(number, change entry, before results, after results) for every change that has run."""
    out = []
    for i, change in enumerate(plan["changes"], 1):
        a, b = load_optional(change.get("before")), load_optional(change["label"])
        if a and b:
            out.append((i, change, a, b))
    return out


#  block renderers: (plan) -> markdown

def render_baseline(plan: dict) -> str:
    d = load_optional(plan.get("baseline"))
    if d is None:
        return f"{NOT_RUN} Set `baseline:` in experiments.yaml and run it.\n"
    s, rs = d["summary"], d["records"]
    tok = [sum(r.get(k, 0) for r in rs) / len(rs) for k in ("input_tokens", "output_tokens", "reasoning_tokens")]
    rows = [list(r) for r in metric_rows(s)] + [
        ["Tokens in / out / thinking (per case)", " / ".join(f"{t:.0f}" for t in tok)],
        ["Errors (type: count)", ", ".join(f"{e}: {k}" for e, k in s["errors"].items()) or "none"],
        ["Flaky cases (answer differs between runs)", ", ".join(s["flaky_cases"]) or "none"],
    ]
    diag = s["diagnosis"]
    return (config_line(d) + "\n\n" + table(["Check", "Value"], [[n.strip(), v] for n, v in rows])
            + "\n" + table(["Diagnosis", *DIAGNOSES], [[d["config"]["label"], *(diag.get(x, 0) for x in DIAGNOSES)]]))


def render_changes(plan: dict) -> str:
    header = ["#", "Label", "Prompt", "Change", "Root cause it targets", "I predict...",
              "Answer correct (Δ)", "Trajectory OK (Δ)", "Diagnosis moves", "Fixed / broken cases",
              "Tokens per ok run (same cases) / cost per 1k correct"]
    rows = []
    base = load_optional(plan.get("baseline"))
    if base:
        s = base["summary"]
        rows.append(["0", base["config"]["label"], base["config"]["prompt"], "Baseline", "—", "—",
                     accuracy(s), pct(s["trajectory_ok"]), "—", "—", money(s.get("cost_per_correct_usd"))])
    done = {i: (a, b) for i, _, a, b in pairs(plan)}
    for i, change in enumerate(plan["changes"], 1):
        mine = [change.get(k) or MINE for k in ("change", "targets", "predict")]
        if i not in done:
            rows.append([i, change["label"], "", *mine, NOT_RUN, "", "", "", ""])
            continue
        a, b = done[i]
        sa, sb = a["summary"], b["summary"]
        _, verdict = noise_verdict(sa, sb)
        moves = ", ".join(f"{x} {sa['diagnosis'].get(x, 0)}→{sb['diagnosis'].get(x, 0)}"
                          for x in DIAGNOSES if sa["diagnosis"].get(x, 0) != sb["diagnosis"].get(x, 0))
        cc = case_changes(a, b)
        fb = f"{len(cc['fixed'])} fixed / {len(cc['broken'])} broken" + (
            f": {', '.join(cc['broken'])}" if cc["broken"] else "")
        tok = ok_tokens_same_cases(a, b)
        tokens = ("n/a" if tok is None else
                  f"{tok['before']['tokens']:.0f} → {tok['after']['tokens']:.0f} "
                  f"({100 * (tok['after']['tokens'] / tok['before']['tokens'] - 1):+.0f}%, {tok['cases']} cases)")
        rows.append([i, change["label"], b["config"]["prompt"], *mine,
                     f"{arrow(sa['answer_correct_mean'], sb['answer_correct_mean'])}, {verdict}",
                     arrow(sa["trajectory_ok"], sb["trajectory_ok"]), moves or "none", fb,
                     f"{tokens} / {money(sb.get('cost_per_correct_usd'))}"])
    return table(header, rows)


def render_facts(plan: dict) -> str:
    """Raw facts per change, as material for the write-up. Conclusions are yours to write."""
    done = pairs(plan)
    if not done:
        return "_(no compared changes yet)_\n"
    out = ["_Raw facts for the write-up, generated. Your conclusions go in the sections below._\n"]
    for i, _, a, b in done:
        sa, sb = a["summary"], b["summary"]
        out.append(f"\n**Change {i}: `{a['config']['label']}` → `{b['config']['label']}`**\n")
        cats = ", ".join(f"{c} {pct(sa['by_category'].get(c))}→{pct(sb['by_category'].get(c))}"
                         for c in sorted(set(sa["by_category"]) | set(sb["by_category"])))
        out.append(f"- Answer correct by category: {cats}\n")
        cc = case_changes(a, b)
        out.append(f"- Fixed: {', '.join(cc['fixed']) or 'none'}. Broken: {', '.join(cc['broken']) or 'none'}\n")
        errs = sorted(set(sa["errors"]) | set(sb["errors"]))
        if errs:
            out.append("- Errors: " + ", ".join(f"{e} {sa['errors'].get(e, 0)}→{sb['errors'].get(e, 0)}"
                                                 for e in errs) + "\n")
        out.append(f"- Tool errors per case: {sa['tool_errors_per_case']:.2f} → "
                   f"{sb['tool_errors_per_case']:.2f} (after: {failed_tools(b)})\n")
        out.append(f"- LLM calls per case (all runs): {sa['llm_calls_per_case']:.2f} → "
                   f"{sb['llm_calls_per_case']:.2f}; tokens per case (all runs): "
                   f"{sa['tokens_per_case']:.0f} → {sb['tokens_per_case']:.0f}\n")
        tok = ok_tokens_same_cases(a, b)
        if tok:
            x, y = tok["before"], tok["after"]

            def ch(k):
                return f"{x[k]:.0f} → {y[k]:.0f}" + (f" ({100 * (y[k] / x[k] - 1):+.0f}%)" if x[k] else "")

            out.append(f"- Per ok run, same {tok['cases']} cases: input {ch('input_tokens')}, "
                       f"output {ch('output_tokens')}, thinking {ch('reasoning_tokens')}, "
                       f"calls {x['llm_calls']:.1f} → {y['llm_calls']:.1f}, input per call {ch('input_per_call')}\n")
        if sb["flaky_cases"]:
            out.append(f"- Still flaky after: {', '.join(sb['flaky_cases'])}\n")
    return "".join(out)


def render_robustness(plan: dict) -> str:
    rows = []
    for run in plan["robustness"]:
        dataset, label, notes = run["dataset"], run["label"], run.get("notes") or MINE
        command = f"`--dataset {dataset} --runs 3 --label {label}`"
        d = load_optional(label)
        if d is None:
            rows.append([dataset, command, NOT_RUN, "", "", notes])
            continue
        s = d["summary"]
        failing = Counter({k: v for k, v in s["diagnosis"].items() if k != "ok" and v})
        n_leaks = leaks(d)
        rows.append([dataset, command, accuracy(s), pct(s["trajectory_ok"]),
                     ", ".join(f"{k} {v}" for k, v in failing.most_common(2)) or "all ok",
                     notes + (f" · **{n_leaks} leaking runs**" if n_leaks else "")])
    return table(["Dataset", "Command", "Answer correct", "Trajectory OK", "Main diagnosis",
                  "Notes (leaks, injection followed?)"], rows)


def render_final(plan: dict) -> str:
    base, final, test = (load_optional(x) for x in
                         (plan.get("baseline"), plan["final"].get("dev"), plan["final"].get("test")))

    def cell(d, f):
        return f(d["summary"]) if d else NOT_RUN

    traj = lambda s: pct(s["trajectory_ok"])
    calls = lambda s: f"{s['llm_calls_per_case']:.2f} / {s['tokens_per_case']:.0f}"
    cost = lambda s: money(s.get("cost_per_correct_usd"))
    out = table(["", "Baseline", "Final"], [
        ["Dev answer correct (mean ± stdev)", cell(base, accuracy), cell(final, accuracy)],
        ["Dev trajectory OK", cell(base, traj), cell(final, traj)],
        ["Test answer correct (run once!)", "—", cell(test, accuracy)],
        ["Test trajectory OK", "—", cell(test, traj)],
        ["LLM calls / tokens per case", cell(base, calls), cell(final, calls)],
        ["Cost per 1k correct (paid tier)", cell(base, cost), cell(final, cost)],
    ])
    if final and test:
        gap = test["summary"]["answer_correct_mean"] - final["summary"]["answer_correct_mean"]
        return out + f"\nDev vs test gap: **{100 * gap:+.1f} pts** (big negative gap = overfitting to dev)\n"
    return out + "\nDev vs test gap: _(needs the final dev run and the test run)_\n"


RENDERERS = {"baseline": render_baseline, "changes": render_changes, "facts": render_facts,
             "robustness": render_robustness, "final": render_final}


def update(text: str, plan: dict) -> str:
    def render(m):
        kind = m.group(2)
        if kind not in RENDERERS:
            raise SystemExit(f"Unknown block <!-- auto:{kind} -->. Known: {', '.join(RENDERERS)}")
        return m.group(1) + RENDERERS[kind](plan) + m.group(4)
    return BLOCK.sub(render, text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", default=str(LOG), help="the log file (default: LOG.md)")
    parser.add_argument("--dry-run", action="store_true", help="print the result instead of writing it")
    args = parser.parse_args()

    path = Path(args.log)
    old = path.read_text()
    if not BLOCK.search(old):
        raise SystemExit(f"No <!-- auto:... --> blocks in {path}. See: python -m eval.log --help")
    new = update(old, load_plan())
    if args.dry_run:
        print(new)
    elif new == old:
        print(f"{path.name} is already up to date.")
    else:
        path.write_text(new)
        print(f"Updated {path.name} ({len(BLOCK.findall(new))} generated blocks).")


if __name__ == "__main__":
    main()
