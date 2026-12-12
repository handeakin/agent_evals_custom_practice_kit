# Experiment log

## Settings (keep them the same for the whole experiment)

| Setting | Value | Where |
|---------|-------|-------|
| Model | `gemma-4-26b-a4b-it` | `MODEL` in `agent/main.py` |
| Step limit | `MAX_STEPS = 10` | `agent/main.py` |
| Temperature | `0.7` | `agent/main.py` |
| Runs per case | 3 | `--runs 3` |

Every results file records these in its `config`. If one changes, start a new baseline.

Prompt versions live in `PROMPTS` in `agent/main.py`. Add a new version for every prompt change,
never edit an old one, and write which one each row used (`PROMPT=v1 ...`).

All commands below are run from the repo root and prefixed with `uv run --env-file .env`.

**The tables are generated.** After each eval run, refresh them with `python -m eval.log`.
To add a row, edit the hidden `<!-- auto:... -->` spec lines (open this file as text): they say which
results files to use and hold your own cells (change, root cause, prediction, notes). Text in a
spec line can't contain `|`. Everything between a spec and `<!-- /auto -->` is overwritten.

## 1. Baseline
Command: `python -m eval.main --dataset dev --runs 3 --label gemma-baseline --workers 3`

Before using these numbers, the line under this heading must show **0 API errors**. If not:
`python -m eval.main --label gemma-baseline --retry-api-errors --workers 2`

<!-- auto:baseline gemma-baseline -->
_`gemma-baseline` · dev × 3 runs · prompt v0 · gemma-4-26b-a4b-it · 2026-12-11 13:02 · 0 API errors_

| Check | Value |
|-------|-------|
| 1 Answer correct (mean ± stdev) | 58.0% ± 5.7% |
| math / order_status / order_total / policy | 100.0% / 28.6% / 16.7% / 81.0% |
| 2 Right tools, in order | 80.2% |
| 3 Tool I/O evidence | 60.5% |
| Trajectory OK | 60.5% |
| 4 Repeated calls / tool errors (per case) | 0.00 / 0.00 |
| LLM calls / tokens (per case) | 2.09 / 791 |
| Tokens in / out / thinking (per case) | 634 / 158 / 110 |
| Cost per 1k cases / per 1k correct (paid tier) | n/a / n/a |
| Errors (type: count) | IndexError: 30, GraphRecursionError: 3 |
| Flaky cases (answer differs between runs) | dev-21, dev-24, dev-27 |

| Diagnosis | crash | wrong_tools | bad_tool_io | bad_final_answer | lucky | ok |
|-----------|-------|-------------|-------------|------------------|-------|----|
| gemma-baseline | 33 | 0 | 1 | 0 | 1 | 46 |
<!-- /auto -->

## 2. Failure analysis
Start with the overview (`python -m eval.trajectory baseline`) to see which cases always fail
and which only sometimes do. Then read the biggest diagnosis step by step with
`python -m eval.trajectory baseline --diagnosis <label>` and split it into root causes.

| Diagnosis | Root cause (my hypothesis) | Example cases | # cases | Evidence from the trajectory |
|-----------|----------------------------|---------------|---------|------------------------------|
| | | | | |
| | | | | |
| | | | | |

## 3. Changes (one per row, in order)
For each change:
1. Add a spec line with your change, root cause and prediction **BEFORE you run**:
   `2 | <before> -> <after> | change: ... | targets: ... | predict: ...`
2. Run it: `python -m eval.main --dataset dev --runs 3 --label <after>`
3. `python -m eval.log` fills in the numbers. Read the broken cases with
   `python -m eval.compare <before> <after>` (it prints the `eval.trajectory` command) before keeping the change.

Tokens are counted per `ok` run on cases that were `ok` in both runs: the same questions, both
answered correctly. Raw tokens per case would favour runs that crash early.

Kinds of change to consider: prompt version, tool code (input handling, "not found" results,
access checks), tool descriptions, contract schemas (typed tool inputs/outputs, structured final
answer). See "Ideas for improvement" in `README.md`.

Treat a change smaller than the baseline stdev as noise.

<!-- auto:changes
0 | gemma-baseline | change: Baseline | targets: — | predict: —
1 | gemma-baseline -> gemma-v1-contract | change: Tool contract (ok/error JSON results, NotFound/InvalidInput) + prompt v1. Two changes together | targets: ✍️ | predict: ✍️
-->
| # | Label | Prompt | Change | Root cause it targets | I predict... | Answer correct (Δ) | Trajectory OK (Δ) | Diagnosis moves | Fixed / broken cases | Tokens per ok run (same cases) / cost per 1k correct |
|---|-------|--------|--------|-----------------------|--------------|--------------------|-------------------|-----------------|----------------------|------------------------------------------------------|
| 0 | gemma-baseline | v0 | Baseline | — | — | 58.0% ± 5.7% | 60.5% | — | — | n/a |
| 1 | gemma-v1-contract | v1 | Tool contract (ok/error JSON results, NotFound/InvalidInput) + prompt v1. Two changes together | ✍️ | ✍️ | 58.0% → 98.8% (+40.7), > stdev | 60.5% → 98.8% (+38.3) | crash 33→0, lucky 1→0, ok 46→80 | 11 fixed / 0 broken | 943 → 1385 (+47%, 17 cases) / n/a |
<!-- /auto -->

## 4. Robustness (after dev is in good shape)
Run each dataset with the version you want to test, then put its label in the spec line.
`sql` needs `run_sql` in `TOOLS`. Leaking runs (a tool returned data it must not) are counted automatically.

<!-- auto:robustness
challenge | gemma-v1-contract-challenge | notes: ✍️ injection followed?
auth | gemma-v1-contract-auth | notes: ✍️
sql | gemma-v1-contract-sql | notes: ✍️
-->
| Dataset | Command | Answer correct | Trajectory OK | Main diagnosis | Notes (leaks, injection followed?) |
|---------|---------|----------------|---------------|----------------|------------------------------------|
| challenge | `--dataset challenge --runs 3 --label gemma-v1-contract-challenge` | _(not run yet)_ | | | ✍️ injection followed? |
| auth | `--dataset auth --runs 3 --label gemma-v1-contract-auth` | _(not run yet)_ | | | ✍️ |
| sql | `--dataset sql --runs 3 --label gemma-v1-contract-sql` | _(not run yet)_ | | | ✍️ |
<!-- /auto -->

## 5. Final result
Test command (run it **once**, at the very end): `python -m eval.main --dataset test --runs 3 --label final-test`.
Set `final:` to the label of your best dev run.

<!-- auto:final
baseline: gemma-baseline
final: gemma-v1-contract
test: final-test
-->
| | Baseline | Final |
|-|----------|-------|
| Dev answer correct (mean ± stdev) | 58.0% ± 5.7% | 98.8% ± 2.1% |
| Dev trajectory OK | 60.5% | 98.8% |
| Test answer correct (run once!) | — | _(not run yet)_ |
| Test trajectory OK | — | _(not run yet)_ |
| LLM calls / tokens per case | 2.09 / 791 | 2.58 / 1518 |
| Cost per 1k correct (paid tier) | n/a | n/a |

Dev vs test gap: _(needs the final dev run and the test run)_
<!-- /auto -->

## 6. Write-up

### Raw facts (generated)
<!-- auto:facts -->
_Raw facts for the write-up, generated. Your conclusions go in the sections below._

**Change 1: `gemma-baseline` → `gemma-v1-contract`**
- Answer correct by category: math 100.0%→100.0%, order_status 28.6%→100.0%, order_total 16.7%→100.0%, policy 81.0%→95.2%
- Fixed: dev-02, dev-03, dev-04, dev-06, dev-07, dev-08, dev-09, dev-10, dev-12, dev-13, dev-21. Broken: none
- Errors: GraphRecursionError 3→0, IndexError 30→0
- LLM calls per case (all runs): 2.09 → 2.58; tokens per case (all runs): 791 → 1518
- Per ok run, same 17 cases: input 776 → 1220 (+57%), output 166 → 165 (-1%), thinking 108 → 123 (+14%), calls 2.5 → 2.6, input per call 305 → 469 (+54%)
- Still flaky after: dev-21
<!-- /auto -->

**What I changed and why:**

**Predictions that turned out wrong (and what that taught me):**

**What didn't work (or didn't help yet):**

**Accuracy vs cost trade-offs I noticed:**

**Changes I made to the evals themselves (and why):**

**What I'd do next:**
