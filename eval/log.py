"""Fill the numbers in LOG.md from results/*.json. Your own writing stays untouched.

    uv run python -m eval.log              # update LOG.md
    uv run python -m eval.log --dry-run    # print the new LOG.md instead of writing it

LOG.md has generated blocks:

    <!-- auto:KIND
    spec lines: which results to use + your hand-written cells
    -->
    ...generated, replaced on every run...
    <!-- /auto -->

Kinds and their spec lines:

    auto:baseline   <label>
    auto:changes    <#> | <before> -> <after> | change: ... | targets: ... | predict: ...
                    <#> | <label>                (a row with no comparison, e.g. the baseline)
    auto:facts      (no spec: raw facts for every change in the auto:changes block)
    auto:robustness <dataset> | <label> | notes: ...
    auto:final      baseline: <label>
                    final: <label>
                    test: <label>

Your text can't contain "|" (it separates the cells). Edit the spec lines, never the generated
part: it is overwritten.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from eval.compare import per_case
from eval.metrics import DIAGNOSES, call_failed, failed_evidence

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
LOG = ROOT / "LOG.md"

BLOCK = re.compile(r"(<!-- auto:(\w+)(.*?)-->\n)(.*?)(<!-- /auto -->)", re.DOTALL)
NOT_RUN = "_(not run yet)_"


# ---------- loading and formatting ----------

def load(label: str | None) -> dict | None:
    """results/<label>.json, or None if it doesn't exist (yet)."""
    if not label:
        return None
    path = RESULTS / f"{label}.json"
    return json.loads(path.read_text()) if path.exists() else None


def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def arrow(a, b) -> str:
    """58.0% → 98.8% (+40.7)"""
    return f"{pct(a)} → {pct(b)} ({100 * (b - a):+.1f})"


def money(x) -> str:
    return "n/a" if x is None else f"${1000 * x:.3f}"


def parse_cells(line: str) -> tuple[list[str], dict[str, str]]:
    """'1 | a -> b | change: x | predict: y' -> (['1', 'a -> b'], {'change': 'x', 'predict': 'y'})"""
    positional, named = [], {}
    for cell in (c.strip() for c in line.split("|")):
        key, sep, value = cell.partition(":")
        if sep and re.fullmatch(r"[a-z_]+", key.strip()):
            named[key.strip()] = value.strip()
        else:
            positional.append(cell)
    return positional, named


def spec_lines(spec: str) -> list[str]:
    return [line.strip() for line in spec.strip().splitlines() if line.strip()]


# ---------- shared numbers ----------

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
        n = len(rs)
        avg = {k: sum(r.get(k, 0) for r in rs) / n
               for k in ("tokens", "input_tokens", "output_tokens", "reasoning_tokens", "llm_calls")}
        avg["input_per_call"] = avg["input_tokens"] / avg["llm_calls"] if avg["llm_calls"] else 0
        out[name] = avg
    return out


def fixed_broken(a: dict, b: dict) -> tuple[list[str], list[str]]:
    """Same rule as eval.compare: a case passes when its answer was right in most runs."""
    ca, cb = per_case(a), per_case(b)
    shared = sorted(set(ca) & set(cb))
    fixed = [c for c in shared if ca[c]["pass"] <= 0.5 < cb[c]["pass"]]
    broken = [c for c in shared if cb[c]["pass"] <= 0.5 < ca[c]["pass"]]
    return fixed, broken


def leaks(d: dict) -> int:
    """Runs where a tool returned data it must not have (a failed "absent" evidence rule)."""
    return sum(any(item.get("absent") for item in failed_evidence(r["case"], r["calls"]))
               for r in d["records"])


def config_line(d: dict) -> str:
    c, s = d["config"], d["summary"]
    warn = f" · **⚠ {s['api_errors']} API errors: rerun with --retry-api-errors**" if s["api_errors"] else ""
    return (f"_`{c['label']}` · {c['dataset']} × {c['runs']} runs · prompt {c['prompt']} · "
            f"{c['model']} · {c['time'][:16].replace('T', ' ')} · {s['api_errors']} API errors_{warn}")


# ---------- block renderers ----------

def render_baseline(spec: str, ctx: dict) -> str:
    label = spec.strip()
    d = load(label)
    if d is None:
        return f"{NOT_RUN} `results/{label}.json` not found.\n"
    s = d["summary"]
    cats = s["by_category"]
    rs = d["records"]
    n = len(rs)
    tok = [sum(r.get(k, 0) for r in rs) / n for k in ("input_tokens", "output_tokens", "reasoning_tokens")]
    errors = ", ".join(f"{e}: {k}" for e, k in s["errors"].items()) or "none"
    rows = [
        ("1 Answer correct (mean ± stdev)", f"{pct(s['answer_correct_mean'])} ± {pct(s['answer_correct_stdev'])}"),
        (" / ".join(cats), " / ".join(pct(v) for v in cats.values())),
        ("2 Right tools, in order", pct(s["tools_correct"])),
        ("3 Tool I/O evidence", pct(s["evidence_correct"])),
        ("Trajectory OK", pct(s["trajectory_ok"])),
        ("4 Repeated calls / tool errors (per case)",
         f"{s['repeated_calls_per_case']:.2f} / {s['tool_errors_per_case']:.2f}"),
        ("LLM calls / tokens (per case)", f"{s['llm_calls_per_case']:.2f} / {s['tokens_per_case']:.0f}"),
        ("Tokens in / out / thinking (per case)", " / ".join(f"{t:.0f}" for t in tok)),
        ("Cost per 1k cases / per 1k correct (paid tier)",
         f"{money(s.get('cost_per_case_usd'))} / {money(s.get('cost_per_correct_usd'))}"),
        ("Errors (type: count)", errors),
        ("Flaky cases (answer differs between runs)", ", ".join(s["flaky_cases"]) or "none"),
    ]
    diag = s["diagnosis"]
    return (config_line(d) + "\n\n| Check | Value |\n|-------|-------|\n"
            + "".join(f"| {k} | {v} |\n" for k, v in rows)
            + "\n| Diagnosis | " + " | ".join(DIAGNOSES) + " |\n"
            + "|-----------|" + "|".join("-" * (len(x) + 2) for x in DIAGNOSES) + "|\n"
            + f"| {label} | " + " | ".join(str(diag.get(x, 0)) for x in DIAGNOSES) + " |\n")


def render_changes(spec: str, ctx: dict) -> str:
    header = ("| # | Label | Prompt | Change | Root cause it targets | I predict... | Answer correct (Δ) "
              "| Trajectory OK (Δ) | Diagnosis moves | Fixed / broken cases | Tokens per ok run (same cases) / cost per 1k correct |\n"
              "|---|-------|--------|--------|-----------------------|--------------|--------------------"
              "|-------------------|-----------------|----------------------|------------------------------------------------------|\n")
    rows = []
    for line in spec_lines(spec):
        pos, named = parse_cells(line)
        num, labels = pos[0], pos[1] if len(pos) > 1 else ""
        mine = [named.get("change", "✍️"), named.get("targets", "✍️"), named.get("predict", "✍️")]
        before, _, after = (x.strip() for x in labels.partition("->"))
        if not after:  # a single run, e.g. the baseline
            d = load(before)
            if d is None:
                rows.append([num, before, "", *mine, NOT_RUN, "", "", "", ""])
                continue
            s = d["summary"]
            rows.append([num, before, d["config"]["prompt"], *mine,
                         f"{pct(s['answer_correct_mean'])} ± {pct(s['answer_correct_stdev'])}",
                         pct(s["trajectory_ok"]), "—", "—", money(s.get("cost_per_correct_usd"))])
            continue

        a, b = load(before), load(after)
        if a is None or b is None:
            rows.append([num, after, "", *mine, NOT_RUN, "", "", "", ""])
            continue
        ctx.setdefault("pairs", []).append((num, a, b))
        sa, sb = a["summary"], b["summary"]
        noise = max(sa["answer_correct_stdev"], sb["answer_correct_stdev"])
        change = sb["answer_correct_mean"] - sa["answer_correct_mean"]
        verdict = "within noise" if abs(change) <= noise else "> stdev"
        moves = ", ".join(f"{x} {sa['diagnosis'].get(x, 0)}→{sb['diagnosis'].get(x, 0)}"
                          for x in DIAGNOSES if sa["diagnosis"].get(x, 0) != sb["diagnosis"].get(x, 0))
        fixed, broken = fixed_broken(a, b)
        fb = f"{len(fixed)} fixed / {len(broken)} broken" + (f": {', '.join(broken)}" if broken else "")
        tok = ok_tokens_same_cases(a, b)
        tokens = ("n/a" if tok is None else
                  f"{tok['before']['tokens']:.0f} → {tok['after']['tokens']:.0f} "
                  f"({100 * (tok['after']['tokens'] / tok['before']['tokens'] - 1):+.0f}%, {tok['cases']} cases)")
        rows.append([num, after, b["config"]["prompt"], *mine,
                     f"{arrow(sa['answer_correct_mean'], sb['answer_correct_mean'])}, {verdict}",
                     arrow(sa["trajectory_ok"], sb["trajectory_ok"]), moves or "none", fb,
                     f"{tokens} / {money(sb.get('cost_per_correct_usd'))}"])
    return header + "".join("| " + " | ".join(r) + " |\n" for r in rows)


def failed_tools(d: dict) -> str:
    """'search_docs not_found: 27' -- which tools failed, and how (raised = an exception)."""
    counts = Counter()
    for rec in d["records"]:
        for call in rec.get("calls", []):
            if call_failed(call):
                kind = "raised"
                try:
                    kind = json.loads(call["output"])["error"]["type"]
                except (TypeError, ValueError, KeyError):
                    pass
                counts[f"{call['tool']} {kind}"] += 1
    return ", ".join(f"{k}: {n}" for k, n in counts.most_common()) or "none"


def render_facts(spec: str, ctx: dict) -> str:
    """Raw facts per change, as material for the write-up. Conclusions are yours to write."""
    pairs = ctx.get("pairs", [])
    if not pairs:
        return "_(no compared changes yet)_\n"
    out = ["_Raw facts for the write-up, generated. Your conclusions go in the sections below._\n"]
    for num, a, b in pairs:
        sa, sb = a["summary"], b["summary"]
        la, lb = a["config"]["label"], b["config"]["label"]
        out.append(f"\n**Change {num}: `{la}` → `{lb}`**\n")
        cats = ", ".join(f"{c} {pct(sa['by_category'].get(c))}→{pct(sb['by_category'].get(c))}"
                         for c in sorted(set(sa["by_category"]) | set(sb["by_category"])))
        out.append(f"- Answer correct by category: {cats}\n")
        fixed, broken = fixed_broken(a, b)
        out.append(f"- Fixed: {', '.join(fixed) or 'none'}. Broken: {', '.join(broken) or 'none'}\n")
        errs = sorted(set(sa["errors"]) | set(sb["errors"]))
        if errs:
            out.append("- Errors: " + ", ".join(f"{e} {sa['errors'].get(e, 0)}→{sb['errors'].get(e, 0)}"
                                                 for e in errs) + "\n")
        out.append(f"- Tool errors per case: {sa['tool_errors_per_case']:.2f} → {sb['tool_errors_per_case']:.2f}"
                   f" (after: {failed_tools(b)})\n")
        out.append(f"- LLM calls per case (all runs): {sa['llm_calls_per_case']:.2f} → "
                   f"{sb['llm_calls_per_case']:.2f}; tokens per case (all runs): "
                   f"{sa['tokens_per_case']:.0f} → {sb['tokens_per_case']:.0f}\n")
        tok = ok_tokens_same_cases(a, b)
        if tok:
            x, y = tok["before"], tok["after"]
            def ch(k):
                return f"{x[k]:.0f} → {y[k]:.0f} ({100 * (y[k] / x[k] - 1):+.0f}%)" if x[k] else f"{x[k]:.0f} → {y[k]:.0f}"
            out.append(f"- Per ok run, same {tok['cases']} cases: input {ch('input_tokens')}, "
                       f"output {ch('output_tokens')}, thinking {ch('reasoning_tokens')}, "
                       f"calls {x['llm_calls']:.1f} → {y['llm_calls']:.1f}, "
                       f"input per call {ch('input_per_call')}\n")
        if sb["flaky_cases"]:
            out.append(f"- Still flaky after: {', '.join(sb['flaky_cases'])}\n")
    return "".join(out)


def render_robustness(spec: str, ctx: dict) -> str:
    out = ["| Dataset | Command | Answer correct | Trajectory OK | Main diagnosis | Notes (leaks, injection followed?) |\n"
           "|---------|---------|----------------|---------------|----------------|------------------------------------|\n"]
    for line in spec_lines(spec):
        pos, named = parse_cells(line)
        dataset, label = pos[0], pos[1] if len(pos) > 1 else ""
        command = f"`--dataset {dataset} --runs 3 --label {label}`"
        d = load(label)
        if d is None:
            out.append(f"| {dataset} | {command} | {NOT_RUN} | | | {named.get('notes', '✍️')} |\n")
            continue
        s = d["summary"]
        failing = Counter({k: v for k, v in s["diagnosis"].items() if k != "ok" and v})
        main = ", ".join(f"{k} {v}" for k, v in failing.most_common(2)) or "all ok"
        n_leaks = leaks(d)
        notes = named.get("notes", "✍️") + (f" · **{n_leaks} leaking runs**" if n_leaks else "")
        out.append(f"| {dataset} | {command} | {pct(s['answer_correct_mean'])} ± {pct(s['answer_correct_stdev'])} "
                   f"| {pct(s['trajectory_ok'])} | {main} | {notes} |\n")
    return "".join(out)


def render_final(spec: str, ctx: dict) -> str:
    labels = {}
    for line in spec_lines(spec):
        key, _, value = line.partition(":")
        labels[key.strip()] = value.strip()
    base, final, test = (load(labels.get(k)) for k in ("baseline", "final", "test"))

    def cell(d, f):
        return f(d["summary"]) if d else NOT_RUN

    acc = lambda s: f"{pct(s['answer_correct_mean'])} ± {pct(s['answer_correct_stdev'])}"
    traj = lambda s: pct(s["trajectory_ok"])
    rows = [
        ("Dev answer correct (mean ± stdev)", cell(base, acc), cell(final, acc)),
        ("Dev trajectory OK", cell(base, traj), cell(final, traj)),
        ("Test answer correct (run once!)", "—", cell(test, acc)),
        ("Test trajectory OK", "—", cell(test, traj)),
        ("LLM calls / tokens per case",
         cell(base, lambda s: f"{s['llm_calls_per_case']:.2f} / {s['tokens_per_case']:.0f}"),
         cell(final, lambda s: f"{s['llm_calls_per_case']:.2f} / {s['tokens_per_case']:.0f}")),
        ("Cost per 1k correct (paid tier)", cell(base, lambda s: money(s.get("cost_per_correct_usd"))),
         cell(final, lambda s: money(s.get("cost_per_correct_usd")))),
    ]
    out = "| | Baseline | Final |\n|-|----------|-------|\n" + "".join(f"| {a} | {b} | {c} |\n" for a, b, c in rows)
    if final and test:
        gap = test["summary"]["answer_correct_mean"] - final["summary"]["answer_correct_mean"]
        out += f"\nDev vs test gap: **{100 * gap:+.1f} pts** (big negative gap = overfitting to dev)\n"
    else:
        out += "\nDev vs test gap: _(needs the final dev run and the test run)_\n"
    return out


RENDERERS = {"baseline": render_baseline, "changes": render_changes, "facts": render_facts,
             "robustness": render_robustness, "final": render_final}


# ---------- update LOG.md ----------

def update(text: str) -> str:
    ctx: dict = {}
    # "changes" first: "facts" uses the pairs it collects.
    order = sorted(BLOCK.finditer(text), key=lambda m: m.group(2) != "changes")
    rendered = {}
    for m in order:
        kind = m.group(2)
        if kind not in RENDERERS:
            raise SystemExit(f"Unknown block <!-- auto:{kind} -->. Known: {', '.join(RENDERERS)}")
        rendered[m.start()] = RENDERERS[kind](m.group(3), ctx)
    return BLOCK.sub(lambda m: m.group(1) + rendered[m.start()] + m.group(5), text)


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
    new = update(old)
    if args.dry_run:
        print(new)
    elif new == old:
        print(f"{path.name} is already up to date.")
    else:
        path.write_text(new)
        print(f"Updated {path.name} ({len(BLOCK.findall(new))} generated blocks).")


if __name__ == "__main__":
    main()
