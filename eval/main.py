"""Eval runner: run the agent on a dataset, score every run, save results/<label>.json.

    uv run --env-file .env python -m eval.main --dataset dev --runs 3 --label baseline
"""

import argparse
import json
import os
import re
import shutil
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from agent.context import Context
from agent.main import MAX_STEPS, MODEL, PROMPT_VERSION, TEMPERATURE, build_agent
from eval.cost import cost_usd
from eval.fingerprint import code_hash, dataset_hash
from eval.metrics import DIAGNOSES, score_run

ROOT = Path(__file__).parent.parent
DATASETS = ROOT / "dataset"
RESULTS = ROOT / "results"


# ---------- step 1: one case -> one run record ----------

def message_text(message) -> str:
    """Gemini returns content as a list of parts: [{'type': 'text', 'text': ...}, ...]."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content
                   if isinstance(part, dict) and part.get("type") == "text")


def to_run_record(messages: list, error: str | None = None) -> dict:
    """LangChain messages -> {"answer", "calls", "error", "llm_calls", "tokens"} (see metrics.py)."""
    outputs = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    calls, llm_calls, answer = [], 0, ""
    tokens = input_tokens = output_tokens = reasoning_tokens = 0

    for m in messages:
        if not isinstance(m, AIMessage):
            continue
        llm_calls += 1
        usage = m.usage_metadata or {}
        tokens += usage.get("total_tokens", 0)
        input_tokens += usage.get("input_tokens", 0)
        output_tokens += usage.get("output_tokens", 0)        # includes thinking tokens
        reasoning_tokens += (usage.get("output_token_details") or {}).get("reasoning", 0)
        for tc in m.tool_calls:
            result = outputs.get(tc["id"])          # None if the run stopped before the tool ran
            calls.append({
                "tool": tc["name"],
                "args": tc["args"],
                "output": message_text(result) if result else None,
                "error": result is not None and result.status == "error",
            })
        if not m.tool_calls:
            answer = message_text(m)                # the last AI message without tool calls

    return {"answer": answer, "calls": calls, "error": error,
            "llm_calls": llm_calls, "tokens": tokens, "input_tokens": input_tokens,
            "output_tokens": output_tokens, "reasoning_tokens": reasoning_tokens,
            "cost_usd": cost_usd(MODEL, input_tokens, output_tokens)}


def run_case(agent, case: dict) -> dict:
    """Run the agent once. Uses stream() so a crash still keeps the trajectory up to that point."""
    context = Context(**case.get("context", {}))
    inputs = {"messages": [{"role": "user", "content": case["question"]}]}
    messages, error = [], None
    try:
        for state in agent.stream(inputs, {"recursion_limit": MAX_STEPS},
                                  context=context, stream_mode="values"):
            messages = state["messages"]
    except Exception as e:  # GraphRecursionError, tool exceptions, API errors...
        error = f"{type(e).__name__}: {e}"
    return to_run_record(messages, error)


# ---------- step 2: a whole dataset, N runs each ----------

def load_cases(name: str) -> list[dict]:
    """'dev' -> dataset/dev.jsonl. A path to a .jsonl file also works."""
    path = Path(name) if name.endswith(".jsonl") else DATASETS / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


API_ERROR_MARKERS = (
    "RateLimit", "RESOURCE_EXHAUSTED", "429",          # over the rate limit / quota
    "GoogleAPIError", "500 INTERNAL", "503 UNAVAILABLE",  # server errors (common on Gemma 4)
)


def is_api_error(error: str | None) -> bool:
    """Rate limit, quota and temporary server errors: noise from the API, not an agent failure."""
    return bool(error) and any(marker in error for marker in API_ERROR_MARKERS)


def retry_delay(error: str) -> float:
    """Gemini says how long to wait: '... Please retry in 17.5s'."""
    match = re.search(r"retry in ([\d.]+)s", error)
    return float(match.group(1)) + 1 if match else 30.0


def run_case_with_retry(agent, case: dict, max_retries: int) -> dict:
    """run_case, but wait and retry when the API says we're over the per-minute limit."""
    for attempt in range(max_retries + 1):
        run = run_case(agent, case)
        if not is_api_error(run["error"]) or attempt == max_retries:
            return run
        if "PerDay" in run["error"]:  # daily quota: waiting a few seconds won't help
            print(f"    {case['id']}: daily quota used up, not retrying", flush=True)
            return run
        delay = retry_delay(run["error"])
        print(f"    {case['id']}: rate limited, retry {attempt + 1}/{max_retries} in {delay:.0f}s",
              flush=True)
        time.sleep(delay)
    return run


def all_jobs(cases: list[dict], runs: int) -> list[tuple[dict, int]]:
    """(case, run number) for every case and run."""
    return [(case, r) for r in range(1, runs + 1) for case in cases]


def run_all(agent, jobs: list[tuple[dict, int]], workers: int, max_retries: int) -> list[dict]:
    """Run every (case, run number) job, in parallel. Returns one record per job."""
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_case_with_retry, agent, case, max_retries): (case, r)
                   for case, r in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            case, r = futures[future]
            run = future.result()
            scores = score_run(case, run)
            records.append({"id": case["id"], "category": case["category"], "run": r,
                            "case": case, **run, "scores": scores})
            print(f"[{i:>3}/{len(jobs)}] {case['id']:<8} run {r}  {scores['diagnosis']}", flush=True)
    records.sort(key=lambda rec: (rec["run"], rec["id"]))
    return records


def save(label: str, dataset: str, runs: int, records: list[dict], summary: dict) -> Path:
    """results/<label>.json = config (what was run) + summary (numbers) + records (every run)."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{label}.json"
    config = {"label": label, "dataset": dataset, "runs": runs, "model": MODEL,
              "prompt": PROMPT_VERSION, "temperature": TEMPERATURE, "max_steps": MAX_STEPS,
              "time": datetime.now().isoformat(timespec="seconds"),
              # CI checks these against the repo: different = results made with other code/data.
              "code_hash": code_hash(), "dataset_hash": dataset_hash(dataset)}
    path.write_text(json.dumps({"config": config, "summary": summary, "records": records}, indent=1))
    return path


# ---------- step 3: summary + command line ----------

def rate(records: list[dict], key: str) -> float:
    return sum(r["scores"][key] for r in records) / len(records) if records else 0.0


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def cost_summary(records: list[dict]) -> dict:
    """Cost numbers. Runs saved before cost tracking have no cost_usd and are left out."""
    priced = [r for r in records if r.get("cost_usd") is not None]
    total = sum(r["cost_usd"] for r in priced)
    correct = sum(r["scores"]["answer_correct"] for r in priced)
    return {
        "priced_runs": len(priced),
        "input_tokens_per_case": mean(r["input_tokens"] for r in priced),
        "output_tokens_per_case": mean(r["output_tokens"] for r in priced),
        "reasoning_tokens_per_case": mean(r["reasoning_tokens"] for r in priced),
        "cost_total_usd": total,
        "cost_per_case_usd": total / len(priced) if priced else None,
        # Accuracy vs cost in one number: what you pay for each right answer.
        "cost_per_correct_usd": total / correct if correct else None,
    }


def summarize(records: list[dict]) -> dict:
    runs = sorted({r["run"] for r in records})
    per_run = [rate([r for r in records if r["run"] == n], "answer_correct") for n in runs]
    categories = sorted({r["category"] for r in records})

    # Cases whose answer was right in some runs and wrong in others.
    by_case: dict[str, set] = {}
    for r in records:
        by_case.setdefault(r["id"], set()).add(r["scores"]["answer_correct"])
    flaky = sorted(cid for cid, outcomes in by_case.items() if len(outcomes) > 1)

    return {
        "answer_correct_mean": mean(per_run),
        "answer_correct_stdev": statistics.stdev(per_run) if len(per_run) > 1 else 0.0,
        "answer_correct_per_run": per_run,
        "by_category": {c: rate([r for r in records if r["category"] == c], "answer_correct")
                        for c in categories},
        "tools_correct": rate(records, "tools_correct"),
        "evidence_correct": rate(records, "evidence_correct"),
        "trajectory_ok": rate(records, "trajectory_ok"),
        "repeated_calls_per_case": mean(r["scores"]["repeated_calls"] for r in records),
        "tool_errors_per_case": mean(r["scores"]["tool_errors"] for r in records),
        "llm_calls_per_case": mean(r["llm_calls"] for r in records),
        "tokens_per_case": mean(r["tokens"] for r in records),
        **cost_summary(records),
        "diagnosis": {d: sum(r["scores"]["diagnosis"] == d for r in records) for d in DIAGNOSES},
        "errors": dict(Counter(r["error"].split(":")[0] for r in records if r["error"])),
        "api_errors": sum(is_api_error(r["error"]) for r in records),
        "flaky_cases": flaky,
    }


def print_summary(s: dict, n_records: int) -> None:
    pct = lambda x: f"{100 * x:.1f}%"
    print(f"\n{'=' * 60}")
    print(f"1 Answer correct     {pct(s['answer_correct_mean'])} ± {pct(s['answer_correct_stdev'])}"
          f"   per run: {', '.join(pct(x) for x in s['answer_correct_per_run'])}")
    for cat, value in s["by_category"].items():
        print(f"    {cat:<17}{pct(value)}")
    print(f"2 Right tools        {pct(s['tools_correct'])}")
    print(f"3 Tool I/O evidence  {pct(s['evidence_correct'])}")
    print(f"  Trajectory OK      {pct(s['trajectory_ok'])}")
    print(f"4 Repeated calls     {s['repeated_calls_per_case']:.2f} / case"
          f"   tool errors {s['tool_errors_per_case']:.2f} / case")
    print(f"  LLM calls          {s['llm_calls_per_case']:.2f} / case"
          f"   tokens {s['tokens_per_case']:.0f} / case")
    if s["priced_runs"]:
        per_correct = s["cost_per_correct_usd"]
        print(f"  Tokens in / out    {s['input_tokens_per_case']:.0f} / "
              f"{s['output_tokens_per_case']:.0f} per case"
              f"   (thinking {s['reasoning_tokens_per_case']:.0f})")
        per_correct_text = f"${1000 * per_correct:.3f}" if per_correct else "n/a (none correct)"
        print(f"  Cost (paid tier)   ${s['cost_total_usd']:.4f} total"
              f"   ${1000 * s['cost_per_case_usd']:.3f} per 1k cases"
              f"   {per_correct_text} per 1k correct")
    if s["priced_runs"] < n_records:
        print(f"  ({n_records - s['priced_runs']} runs have no cost: saved before cost tracking,"
              " or the model is missing from eval/cost.py PRICES)")
    print(f"\nDiagnosis (all {n_records} runs):")
    for d, n in s["diagnosis"].items():
        print(f"    {d:<17}{n}")
    if s["errors"]:
        print(f"\nErrors: {s['errors']}")
        print("    GraphRecursionError = agent ran out of steps (a real failure);"
              " 429 / quota / ResourceExhausted = API noise")
    if s["api_errors"]:
        print(f"\n!! {s['api_errors']} runs failed with API errors, so these numbers are too low."
              "\n   Rerun just those: add --retry-api-errors (same --label)")
    if s["flaky_cases"]:
        print(f"Flaky (answer differs between runs): {', '.join(s['flaky_cases'])}")


def retry_api_errors(label: str, workers: int, max_retries: int) -> None:
    """Rerun only the runs in results/<label>.json that failed with an API error; keep the rest."""
    path = RESULTS / f"{label}.json"
    data = json.loads(path.read_text())
    config, records = data["config"], data["records"]

    # Mixing runs made with different settings would make the numbers meaningless.
    now = {"model": MODEL, "prompt": PROMPT_VERSION, "max_steps": MAX_STEPS}
    if "code_hash" in config:  # results saved before fingerprints existed don't have it
        now["code_hash"] = code_hash()
    changed = {k: (config[k], v) for k, v in now.items() if config[k] != v}
    if changed:
        raise SystemExit(f"Settings changed since {path.name} was made (was, now): {changed}. "
                         "Change them back, or do a fresh run with a new --label.")

    redo = [r for r in records if is_api_error(r["error"])]
    if not redo:
        print(f"No API errors in {path.name}. Nothing to rerun.")
        return
    print(f"Rerunning {len(redo)} of {len(records)} runs that hit API errors | model={MODEL}\n")

    backup = path.with_name(f"{label}.before-retry.json")
    shutil.copy(path, backup)

    fresh = run_all(build_agent(), [(r["case"], r["run"]) for r in redo], workers, max_retries)
    by_key = {(r["id"], r["run"]): r for r in fresh}
    records = [by_key.get((r["id"], r["run"]), r) for r in records]

    summary = summarize(records)
    print_summary(summary, len(records))
    print(f"\nSaved {save(label, config['dataset'], config['runs'], records, summary)}"
          f"  (previous version: {backup.name})")


def rescore(label: str) -> None:
    """Re-score the saved runs in results/<label>.json with the current eval/metrics.py.

    No model calls: answers and tool calls stay exactly as recorded, and so does the config
    (model, prompt, code_hash, ...), because the agent didn't change, only the scoring.
    Each run is scored against the case saved with it, not the current dataset file.
    """
    path = RESULTS / f"{label}.json"
    if not path.exists():
        raise SystemExit(f"Not found: {path}")
    data = json.loads(path.read_text())
    old = data["summary"]

    changed = 0
    for rec in data["records"]:
        scores = score_run(rec["case"], rec)
        changed += scores != rec["scores"]
        rec["scores"] = scores
    if not changed:
        print(f"Scores in {path.name} are already up to date. Nothing changed.")
        return

    backup = path.with_name(f"{label}.before-rescore.json")
    shutil.copy(path, backup)
    data["summary"] = summarize(data["records"])
    data["config"]["rescored"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(data, indent=1))

    print(f"Re-scored {changed} of {len(data['records'])} runs in {path.name}  (previous version: {backup.name})")
    for key, new in data["summary"].items():
        if isinstance(new, (int, float)) and old.get(key) != new:
            before = old.get(key)
            before = f"{before:.3g}" if isinstance(before, (int, float)) else "—"
            print(f"  {key:<28} {before:>8} -> {new:.3g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="dev", help="dev, test, auth, challenge, sql, or a .jsonl path")
    parser.add_argument("--runs", type=int, default=1, help="runs per case (use 3 for real numbers)")
    parser.add_argument("--label", required=True, help="saved as results/<label>.json")
    parser.add_argument("--workers", type=int, default=4, help="parallel runs (lower it on 429 errors)")
    parser.add_argument("--ids", help="only these case ids, comma-separated (e.g. dev-01,dev-08)")
    parser.add_argument("--max-retries", type=int, default=5,
                        help="retries per run when rate limited (waits as long as the API asks)")
    parser.add_argument("--retry-api-errors", action="store_true",
                        help="rerun only the runs in results/<label>.json that hit API errors")
    parser.add_argument("--rescore", action="store_true",
                        help="re-score results/<label>.json with the current metrics (no model calls, no key)")
    args = parser.parse_args()

    if args.rescore:
        rescore(args.label)
        return

    if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        raise SystemExit("GOOGLE_API_KEY is not set. Add it to .env and run with: uv run --env-file .env ...")

    if args.retry_api_errors:
        retry_api_errors(args.label, args.workers, args.max_retries)
        return

    cases = load_cases(args.dataset)
    if args.ids:
        wanted = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    print(f"{len(cases)} cases x {args.runs} runs | model={MODEL} prompt={PROMPT_VERSION} "
          f"max_steps={MAX_STEPS}\n")

    records = run_all(build_agent(), all_jobs(cases, args.runs), args.workers, args.max_retries)
    summary = summarize(records)
    print_summary(summary, len(records))
    print(f"\nSaved {save(args.label, args.dataset, args.runs, records, summary)}")


if __name__ == "__main__":
    main()
