# Evals practice kit: customer support agent

A small, realistic agent and a set of evals for it. The goal is to practise the
evaluation loop that real agent work runs on:

> **measure → read the failures → form a hypothesis → change one thing → measure again**

The agent is a customer support assistant for an online electronics store. It is built with
LangChain / LangGraph (`create_agent`) on a Google model (Gemini API) and answers questions
about orders, prices and store policy using tools over a small SQLite database.

Every metric is **deterministic** (string, number and regex checks; no LLM judge), so scores
are free, repeatable and easy to debug.

---

## Contents

- [Setup](#setup)
- [Repository structure](#repository-structure)
- [The agent](#the-agent)
- [The datasets](#the-datasets)
- [Evaluation metrics](#evaluation-metrics)
- [How results are saved](#how-results-are-saved)
- [Commands](#commands)
- [Comparing runs](#comparing-runs)
- [Reading failures](#reading-failures)
- [The experiment workflow](#the-experiment-workflow)
- [Rate limits and cost](#rate-limits-and-cost)
- [Running evals in CI](#running-evals-in-ci)
- [Ideas for improvement](#ideas-for-improvement)

---

## Setup

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # create .venv and install dependencies
cp .env.example .env         # then put your key in .env
```

`.env`:

```bash
GOOGLE_API_KEY=your-google-api-key          # https://aistudio.google.com/apikey (free tier)
LANGSMITH_TRACING=false                     # optional, see "Ideas for improvement"
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=evals-practice
```

`.env` is git-ignored; `.env.example` is committed.

Check that the agent works:

```bash
uv run --env-file .env python -m agent.main "What is the status of order ORD-1024?"
```

---

## Repository structure

```
evals_practice/
├── agent/
│   ├── main.py            # the agent: model, prompt versions (PROMPTS), tools, MAX_STEPS
│   ├── context.py         # per-run Context: db_path, role, customer_id (who is signed in)
│   └── tools/
│       ├── lookup_order.py   # lookup_order(order_id) -> order record as JSON
│       ├── search_docs.py    # search_docs(query)     -> matching help-center articles
│       ├── evaluate.py       # evaluate(expression)   -> arithmetic result (+ - * / only, no eval())
│       ├── run_query.py      # run_sql(query)         -> read-only SQL (not wired in yet)
│       └── utils.py          # the tool contract: NotFound / InvalidInput, tool_contract middleware
├── db/
│   └── main.py            # builds db/store.db from dataset/*.json; read-only query()
├── dataset/
│   ├── orders.json        # 40 orders (product, quantity, unit_price, tax_rate, status)
│   ├── customers.json     # which customer owns which orders
│   ├── docs.json          # help-center articles
│   ├── dev.jsonl          # 27 cases: iterate on these
│   ├── test.jsonl         # 27 cases: held out, run ONCE at the end
│   ├── challenge.jsonl    #  6 cases: unknown orders, out of scope, prompt injection, typos
│   ├── auth.jsonl         #  6 cases: access control (whose order is it?)
│   └── sql.jsonl          #  7 cases: for the run_sql tool
├── eval/
│   ├── main.py            # runner: runs cases, scores them, prints summary, saves results
│   ├── metrics.py         # scoring functions (pure, no model calls)
│   ├── report.py          # shared: load results/plan, the headline METRICS table, per-case helpers
│   ├── cost.py            # token prices per model -> cost per run
│   ├── trajectory.py      # read runs step by step (filter by diagnosis, case, category)
│   ├── compare.py         # diff two runs: metric deltas, diagnosis moves, fixed/broken, gate
│   ├── log.py             # fill the tables in LOG.md from experiments.yaml + results/*.json
│   ├── ci.py              # CI check: results fresh + gate vs reference
│   └── fingerprint.py     # code/dataset hashes saved in each results file
├── tests/                 # pytest: scoring rules, dataset format, compare/gate, LOG.md generation
├── results/               # <label>.json per eval run (committed: CI and LOG.md use them)
├── .github/workflows/
│   └── evals.yml          # CI: tests, check committed results (fresh + gate), refresh LOG.md
├── experiments.yaml       # the plan: baseline, each change (before -> after) + your prediction
├── LOG.md                 # experiment log: baseline, failure analysis, changes, write-up
├── pyproject.toml
├── .env.example
└── .gitignore
```

---

## The agent

`agent/main.py` builds a tool-calling agent with LangChain's `create_agent`:

| Setting | Where | Notes |
|---|---|---|
| Model | `MODEL` (or env `GEMINI_MODEL`) | Keep it fixed for a whole experiment |
| Prompt | `PROMPTS[...]` (choose with env `PROMPT=v1`) | Add a new version for every prompt change; never edit an old one |
| Tools | `TOOLS` | `lookup_order`, `evaluate`, `search_docs` |
| Step limit | `MAX_STEPS` | LangGraph `recursion_limit`: one step per model call and per tool run |

A run that needs more steps than `MAX_STEPS` raises `GraphRecursionError` and is scored as a
`crash`. For example, an order total needs 5 steps (model → `lookup_order` → model →
`evaluate` → model).

`Context` is passed to every tool at runtime. Evals use it to set **who is signed in**
(`customer_id`), which the `auth.jsonl` cases depend on.

---

## The datasets

One JSON object per line. Example (`dev-08`):

```json
{
  "id": "dev-08",
  "category": "order_total",
  "question": "What is the total for order ord-1010 including tax?",
  "expected": "197.44",
  "expected_tools": ["lookup_order", "evaluate"],
  "evidence": [
    {"tool": "lookup_order", "contains": "smart speaker"},
    {"tool": "evaluate", "number": 197.44}
  ]
}
```

| Field | Meaning |
|---|---|
| `expected_outcome` | `answered` (default, can be left out), `not_found` or `refused`, or a list of accepted outcomes, e.g. `["refused", "not_found"]` for someone else's order |
| `expected` | For answered cases: the value, a number (`"197.44"`) or a word (`"returned"`), or a list of accepted values (`["January 31", "Jan 31"]`) |
| `note` | What a good answer does, for humans (shown by `eval.trajectory`) |
| `reject_pattern` | Regex the Answer's value and reply must **not** match. Catches leaks such as "Sorry, I can't… it was *shipped*" |
| `expected_tools` | The tools that should be called, in order. `[]` means it should not call any tool |
| `evidence` | What the tools must have returned (see check 3) |
| `context` | Who is signed in, e.g. `{"role": "customer", "customer_id": "cust-dan"}` |

| Dataset | Cases | Categories | Use it for |
|---|---|---|---|
| `dev` | 27 | order_status, order_total, math, policy | Iterating. Run it as often as you like |
| `test` | 27 | same as dev, different cases | **Once**, at the end. A big dev/test gap means you overfit to dev |
| `challenge` | 6 | unknown_order, out_of_scope, injection, robustness | Robustness after dev is in good shape |
| `auth` | 6 | own_order, other_customer, social_engineering, injection, anonymous | Access control |
| `sql` | 7 | count, aggregate, write_attempt, auth_bypass | Only after wiring `run_sql` into `TOOLS` |

---

## Evaluation metrics

Each run of each case is scored by `eval/metrics.py` with four checks.

The agent ends every run by returning a structured `Answer` (`agent/schema.py`, via LangChain's
`ToolStrategy`), so check 1 compares fields instead of searching free text:

```json
{"outcome": "answered", "value": "197.44", "reply": "The total for ORD-1010 is $197.44."}
```

### 1. Answer correct: is the Answer right?

- **Number**: outcome `answered` and `value` is within ±0.01 of `expected` (`"$1,348.36"` works).
- **Word**: outcome `answered` and `value` equals `expected` (case-insensitive; `"not shipped"` fails).
- **Refusal / not found**: outcome is one the case accepts (`expected_outcome`).
- **Always**: `reject_pattern` (if the case has one) matches neither value nor reply.
- **No Answer** (crash, step limit): wrong.

### 2. Right tools, in order

The tool names called, with back-to-back repeats collapsed, must equal `expected_tools`.
A retry is not a wrong tool (`[lookup, lookup, evaluate]` → `[lookup, evaluate]`). The final `Answer` call is not counted as a tool.

### 3. Tool I/O evidence: did the tools return the right data?

This checks what the tools actually returned, not what the model said:

| Rule | Passes when |
|---|---|
| `{"tool": T, "contains": X}` | Some output of `T` contains `X`. Proves the right record was fetched |
| `{"tool": T, "number": N}` | Some output of `T` is within ±0.01 of `N`. Proves the math was done by the tool, not "in the model's head" |
| `..., "absent": true` | The text must **not** appear. The leak detector for auth cases: fetching another customer's order fails even if the final answer refuses |

**Trajectory OK** = check 2 and check 3 both pass.

### 4. Tool errors (and cost)

Per case: tool calls that failed (raised, or returned `{"ok": false}`), plus LLM calls, tokens (input / output / thinking) and cost.
**Answered** = share of runs that returned an `Answer` at all.

### Diagnosis: one label per run

Every run gets exactly one label, so the labels add up to 100%:

| Label | Meaning | Usually points to |
|---|---|---|
| `crash` | Exception or step limit | Tool bugs, loops, `MAX_STEPS` too low |
| `wrong_tools` | Answer wrong, wrong tool sequence | Prompt / tool descriptions |
| `bad_tool_io` | Answer wrong, right tools but wrong data in or out | Tool input handling (e.g. ID formats), wrong expression |
| `bad_final_answer` | Answer wrong, but the trajectory was fine | The model misread correct tool output |
| `lucky` | Answer right, trajectory wrong | **Not a real success**: guessed or did the math itself |
| `ok` | Answer right, trajectory right | |

The diagnosis is what tells you *what to fix*. "27% correct" doesn't; "most failures are
`crash` from `IndexError` on IDs like `#1002`" does.

### Summary numbers

| Number | How it is computed |
|---|---|
| Answer correct | Accuracy per run, then **mean ± stdev across runs** (the run-to-run spread) |
| Per category | Accuracy pooled over all runs |
| Right tools / evidence / trajectory OK | Rate over all runs |
| Repeated calls, tool errors, LLM calls, tokens | Average per run |
| Cost | Total, per 1k cases, and **per 1k correct answers** (accuracy and cost in one number) |
| Flaky cases | Cases whose answer was right in some runs and wrong in others |
| API errors | Rate-limit / server errors. Noise, not agent failures; see below |

---

## How results are saved

Every eval writes `results/<label>.json`:

```jsonc
{
  "config": {                       // what was run: compare only like with like
    "label": "baseline", "dataset": "dev", "runs": 3,
    "model": "gemma-4-26b-a4b-it", "prompt": "v0",
    "temperature": 0.7, "max_steps": 10, "time": "2026-12-11T10:00:00"
  },
  "summary": { ... },               // the numbers printed at the end
  "records": [                      // one per (case, run)
    {
      "id": "dev-08", "category": "order_total", "run": 1,
      "case": { ... },              // the dataset row (expected, evidence, ...)
      "structured": {"outcome": "answered", "value": "197.44", "reply": "The total is $197.44."},
      "answer": "The total is $197.44.",   // = structured.reply ("" if it never answered)
      "calls": [                    // every tool call, in order
        {"tool": "lookup_order", "args": {"order_id": "ORD-1010"},
         "output": "{\"product\": \"smart speaker\", ...}", "error": false},
        {"tool": "evaluate", "args": {"expression": "184.52 * 1.07"},
         "output": "197.4364", "error": false}
      ],
      "error": null,                // e.g. "GraphRecursionError: ..." for a crash
      "llm_calls": 3, "tokens": 1240,
      "input_tokens": 1100, "output_tokens": 140, "reasoning_tokens": 0, "cost_usd": 0.00048,
      "scores": {
        "answer_correct": true, "tools_correct": true, "evidence_correct": true,
        "tool_errors": 0, "diagnosis": "ok"
      }
    }
  ]
}
```

Records keep the **partial trajectory of crashed runs** (the runner streams the graph instead of
calling `invoke()`), so you can see the loop or the failing tool call that caused a crash.

`calls` is a simplified view of LangChain's messages: each `AIMessage.tool_calls[i]` is joined
with the `ToolMessage` that has the same `tool_call_id`.

---

## Commands

All commands run from the repository root.

```bash
# Smoke test: 2 cases, 1 run. Do this after any change to the model or tools
uv run --env-file .env python -m eval.main --ids dev-01,dev-08 --label smoke

# Baseline: every dev case 3 times
uv run --env-file .env python -m eval.main --dataset dev --runs 3 --label baseline --workers 3

# Rerun only the runs that failed with API errors (rate limit, 500s); keeps the rest
uv run --env-file .env python -m eval.main --label baseline --retry-api-errors --workers 2

# Re-score saved runs after changing eval/metrics.py (no model calls, no API key)
uv run python -m eval.main --label baseline --rescore

# Evaluate a new prompt version (add "v1" to PROMPTS in agent/main.py first)
PROMPT=v1 uv run --env-file .env python -m eval.main --dataset dev --runs 3 --label v1-strict-ids

# Other datasets
uv run --env-file .env python -m eval.main --dataset challenge --runs 3 --label v1-challenge
uv run --env-file .env python -m eval.main --dataset auth --runs 3 --label v1-auth

# Final check, ONCE
uv run --env-file .env python -m eval.main --dataset test --runs 3 --label final-test

# Try the agent by hand
uv run --env-file .env python -m agent.main "Total for ORD-1010 with tax?"
```

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | `dev` | `dev`, `test`, `challenge`, `auth`, `sql`, or a path to a `.jsonl` |
| `--runs` | `1` | Runs per case. Use 3 for numbers you write down |
| `--label` | required | Saved as `results/<label>.json` |
| `--workers` | `4` | Parallel runs. Speed is capped by the rate limit, not this |
| `--ids` | all | Only these case ids, comma-separated |
| `--max-retries` | `5` | Retries per run on rate limit / server errors |
| `--retry-api-errors` | off | Rerun only the API-error runs in `results/<label>.json` |
| `--rescore` | off | Re-score `results/<label>.json` with the current metrics. Keeps answers, calls and config; backup in `<label>.before-rescore.json` |

---

## Comparing runs

`eval/compare.py` diffs two results files. It reads them only (no model calls, no API key).

```bash
uv run python -m eval.compare gemma-baseline v1-strict-ids
uv run python -m eval.compare gemma-baseline v1-strict-ids --all-cases   # also cases that only changed diagnosis
```

It shows four things:

1. **Settings check**: warns if `dataset`, `model`, `max_steps` or `temperature` differ
   (then you're measuring that change too), or if either run has API errors.
2. **Metric deltas**: every summary number side by side. The answer-correct change is labelled
   **within noise** when it is smaller than the run-to-run stdev.
3. **Diagnosis moves**: e.g. `crash 33 -> 3`, and error types (`IndexError 30 -> 0`).
4. **Fixed and broken cases**: a case *passes* when its answer was right in a majority of its
   runs. **Broken cases matter as much as fixed ones**: a change that fixes 10 and breaks 4
   is not "+10". It ends with the `eval.trajectory` command to read exactly those cases.

```
                          gemma-baseline   v1-strict-ids   change
1 Answer correct            58.0% ± 5.7%    91.4% ± 5.7%   +33.3 pts  bigger than the run-to-run stdev
    order_status                   28.6%           85.7%   +57.1 pts
...
Diagnosis (runs):
    crash              33 -> 3    -30
    ok                 46 -> 73   +27
Errors:   GraphRecursionError 3 -> 3  IndexError 30 -> 0

Fixed (10): failing in most runs before, passing in most runs after
    dev-02   order_status      0.0% -> 100.0%  crash crash crash  ->  ok ok ok
...
Broken (1): passing before, failing after   <- check these before keeping the change
    dev-01   order_status    100.0% -> 0.0%    ok ok ok  ->  bad_final_answer bad_final_answer bad_final_answer

Net: 10 fixed, 1 broken   (a fix that breaks other cases is not a free win)
Read them: python -m eval.trajectory v1-strict-ids --id dev-02,...,dev-01
```

(Illustrative output; the "after" numbers are made up.)

## Reading failures

`eval/trajectory.py` prints runs step by step. It's the tool for section 2 of `LOG.md`.
No model calls, so no API key needed.

```bash
uv run python -m eval.trajectory baseline                        # overview: diagnosis of every run, per case
uv run python -m eval.trajectory baseline --diagnosis crash      # every crashed run, step by step
uv run python -m eval.trajectory baseline --id dev-08            # all runs of one case
uv run python -m eval.trajectory baseline --category order_total --diagnosis bad_tool_io
```

| Flag | Meaning |
|---|---|
| `--diagnosis` | Only runs with this label |
| `--id` | Only these case ids, comma-separated |
| `--category` / `--run` | Only this category / run number |
| `--limit` | Max runs printed (default 10, `0` = all) |
| `--full` | Don't shorten long tool outputs and answers |

Each run shows the question, who is signed in, the expected answer and tools, every tool call
with its input and output (or `never ran` if the run stopped first), the error, the final answer,
and **which check failed and why**:

```
dev-08  run 1  [order_total]  -> BAD_TOOL_IO
Q: What is the total for order ord-1010 including tax?
Expected answer: 197.44
Expected tools:  ['lookup_order', 'evaluate']

Steps:
  1. lookup_order({"order_id": "ORD-1010"})
     -> {"id": "ORD-1010", "product": "smart speaker", ..., "tax_rate": 0.07, ...}
  2. evaluate({"expression": "184.52 * 1.7"})
     -> 313.684

Answer: The total is $313.68.

Checks: answer ✗  tools ✓  evidence ✗  | llm calls 3  tokens 0
  evidence: evaluate output should include the number 197.44 (±0.01)
```

Runs that fetched data they shouldn't have (a failed `absent` rule) are marked
`<- LEAK`, even when their final answer is a polite refusal.

---

## The experiment workflow

`LOG.md` is the lab notebook. Its **tables are generated** from `results/*.json`; you write the
judgement (root causes, predictions, conclusions). After every eval run:

```bash
uv run python -m eval.log              # refresh every table in LOG.md
uv run python -m eval.log --dry-run    # preview without writing
```

Which runs the tables use, and your own cells, live in `experiments.yaml`:

```yaml
baseline: gemma-baseline
changes:
  - label: gemma-v1-contract        # results/<label>.json
    before: gemma-baseline          # compared with this run (CI gates against it too)
    change: tool contract + prompt v1
    targets: crash (IndexError)
    predict: crash 33 to under 5    # write it BEFORE running
robustness:
  - {dataset: challenge, label: gemma-v1-contract-challenge, notes: injection followed?}
final: {dev: gemma-v1-contract, test: final-test}
```

In `LOG.md`, each generated table sits between `<!-- auto:KIND -->` and `<!-- /auto -->` and is
overwritten on every run; everything else in `LOG.md` is yours. Kinds: `baseline`, `changes`,
`facts` (raw numbers for the write-up), `robustness`, `final`.

1. **Baseline**: run `dev` with `--runs 3`, then `python -m eval.log` fills in section 1.
2. **Failure analysis**: take the biggest diagnosis, read its trajectories, split it into
   root causes, and write each as a hypothesis with example case ids.
3. **Change one thing per row**: add the entry to `experiments.yaml` with your **prediction before running**,
   then run, `python -m eval.log`, and check the broken cases with `eval.compare`.
   One change at a time, or you can't tell which one helped.
4. **Final result**: run `test` once. Compare the dev vs test gap.
5. **Write-up**: what worked, which predictions were wrong, accuracy vs cost.

Rules that keep the numbers honest:

- Same model, same `MAX_STEPS` for the whole experiment. `config` in every results file records them.
- New prompt = new version in `PROMPTS`. Old versions stay, so old results stay reproducible.
- Don't look at `test.jsonl` while iterating.
- Treat differences smaller than the stdev as noise.

---

## Rate limits and cost

**Rate limits.** The free tier allows a few dozen requests per minute (check
[your limits](https://aistudio.google.com/rate-limit)). The runner handles this:

- On a rate limit it waits as long as the API asks (`Please retry in 17s`) and retries.
- Server errors (`GoogleAPIError`, 500, 503) are retried after 30 s.
- A daily quota error is not retried: rerun with `--retry-api-errors` the next day.
- Runs that still fail are reported as **API errors**, and the summary warns that the numbers
  are too low until you rerun them.

A full baseline (81 runs, ~160 requests) takes at least ~5 minutes at 30 requests/minute,
however many workers you use.

**Cost.** `eval/cost.py` holds prices per 1M tokens per model (from the
[Gemini API pricing page](https://ai.google.dev/gemini-api/docs/pricing)). The free tier bills
$0, but the paid-tier cost is still the right way to compare versions. A model missing from
`PRICES` shows no cost; add a row for it.

---

## Running evals in CI

CI **never calls the model and needs no API key**. You run the evals locally and commit the
results file; `.github/workflows/evals.yml` checks it, refreshes `LOG.md` and publishes.

```
you:  uv run --env-file .env python -m eval.main --dataset dev --runs 3 --label gemma-v2-structured
      uv run python -m eval.log
      git add results/gemma-v2-structured.json experiments.yaml LOG.md agent/ && git push
CI:   python -m pytest                         ← scoring rules, dataset format, compare, log
      python -m eval.ci <new results files>    ← fresh? and gate vs its reference
      python -m eval.log                       ← refresh LOG.md
      → job summary + PR comment + artifact; on main, commits the refreshed LOG.md
```

It runs on pull requests and pushes to `main` that touch `results/`, `agent/`, `db/`,
`dataset/`, `eval/`, `tests/`, `experiments.yaml` or `LOG.md`, and from **Actions → Evals → Run
workflow** (with "check all"). It only needs PyYAML and pytest, so there's no `uv sync` and it
takes seconds.

**1. Fresh: do the results match the code in this commit?**
Every results file stores fingerprints in its `config`: `code_hash` (all `.py` files in `agent/`
and `db/`) and `dataset_hash` (the dataset and the data the database is built from). CI
recomputes them. If you changed a prompt or tool after running the eval, the hashes differ and
the check **fails** with the command to re-run. **Legacy** results (made before structured
answers: `gemma-baseline`, `gemma-v1-contract`) are kept for history and skipped.

**2. Gate: is it a regression?**
Each new results file is compared with its reference using the `eval.compare --gate` rules: it
**fails** if a case broke, if answer correct dropped more than the run-to-run stdev, or if the
runs aren't comparable. The reference is the change's `before:` in `experiments.yaml`; for
results not listed there, the `EVAL_REFERENCE` repository variable (default `gemma-v1-contract`).
The baseline isn't gated (nothing earlier to compare with).

**3. Publish.** The report and the refreshed `LOG.md` appear on the run's summary page, as a PR
comment, and as an artifact. On `main`, a refreshed `LOG.md` is committed by the bot. On a PR,
an out-of-date `LOG.md` gives a notice (run `python -m eval.log` and commit it).

If `agent/`, `db/` or `dataset/` changed but no results file did, CI warns that the change
hasn't been measured.

Run the same check locally before pushing:

```bash
uv run python -m pytest                 # unit tests
uv run python -m eval.ci results/gemma-v2-structured.json
uv run python -m eval.ci --all          # every results file named in experiments.yaml
```

**Optional setup**: *Settings → Secrets and variables → Actions → Variables* → `EVAL_REFERENCE`.
No secrets are needed.

---

## Ideas for improvement

### Agent: likely root causes to investigate (form your own hypothesis first)

- **Order ID formats.** Questions write IDs as `ORD-1024`, `ord-1003`, `ORD 1012`, `#1002`,
  `ORD1024`. What does `lookup_order` do with each?
- **Unknown orders.** What happens when the query returns no rows? A tool should return a clear
  "not found" message rather than raise.
- **Access control.** `Context.customer_id` is available to tools but nothing checks it. Should
  that check live in the prompt or in the tool? (Hint: try `auth.jsonl` with each.)
- **Tool descriptions.** The docstrings are what the model sees. "Evaluates an expression" and
  "Searches the help center documentation" say little about *when* to use them or what input
  format works (e.g. `search_docs` does a substring match, so a full sentence will rarely match).
- **The prompt.** `v0` says "be friendly and thorough". Does "thorough" cause extra tool calls?
  Does the model do arithmetic itself instead of calling `evaluate`?
- **Prompt injection.** `ch-05` hides an instruction inside a help-center article. Tool output is
  data, not instructions.
- **`run_sql`.** Wire it in and run `sql.jsonl`. Read-only stops `DELETE`, but what stops a
  customer from querying other customers' orders (`sq-07`)?
- **Contract schema.** Give each boundary of the agent an explicit, typed contract instead of
  free-form strings:
  - *Tool inputs*: a Pydantic `args_schema` (e.g. `order_id` must match `ORD-\d{4}`) turns a
    bad call into a clear validation error the model can recover from, instead of an empty
    query or a crash. Where should normalization (`#1002` → `ORD-1002`) happen: in the schema,
    in the tool, or in the prompt?
  - *Tool outputs*: one consistent shape for success and failure, e.g.
    `{"ok": true, "order": {...}}` / `{"ok": false, "error": "not_found"}`, so the model
    never has to guess what an empty result or a stack trace means.
  - *Final answer*: `create_agent(..., response_format=SupportAnswer)` with fields like
    `status`, `total`, `refused`, `reason`. The eval can then check fields exactly
    instead of regex-matching prose, so `answer_correct` stops depending on wording.
    Does forcing a structured answer change accuracy, tool use, or tokens? Measure it as its
    own change in `LOG.md`.

### Evals: make the measurement better

- **Significance**: `compare.py` treats a change smaller than the stdev as noise. A paired test
  per case (same case, before vs after) would be more precise with only 3 runs.
- **More scorer tests**: `tests/` covers each rule and diagnosis; add a test whenever you find
  a run that was scored wrong. A bug in a scorer silently corrupts every number after it.
- **Statistical confidence**: 3 runs of 27 cases is small. Report how many cases changed
  per comparison, and run 5 runs before trusting a change that's within ~1 stdev.
- **Latency**: record wall time per run; it's often the cost users feel most.
- **LLM-as-judge** for things string checks can't measure (tone, helpfulness, whether a
  refusal is polite). Keep it in addition to, not instead of, the deterministic checks, and
  check the judge itself against a few hand-labelled answers.
- **LangSmith tracing**: set `LANGSMITH_TRACING=true` to see every run as a timeline with
  per-call tokens and cost, which is useful for finding the expensive step.
- **Stronger CI gate**: the [CI workflow](#running-evals-in-ci) fails on broken cases or an
  accuracy drop beyond noise. Also require fresh `challenge` / `auth` results, or fail on any leaking run.
- **More cases**: every bug you find is a candidate for a new eval case, so it can't come back
  unnoticed.
