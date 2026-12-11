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

## 1. Baseline
Command: `python -m eval.main --dataset dev --runs 3 --label baseline --workers 3`

Before filling this in, the summary must show **0 API errors**. If not:
`python -m eval.main --label baseline --retry-api-errors --workers 2`

| Check | Value |
|-------|-------|
| 1 Answer correct (mean ± stdev) | |
| order_status / order_total / math / policy | / / / |
| 2 Right tools, in order | |
| 3 Tool I/O evidence | |
| Trajectory OK | |
| 4 Repeated calls / tool errors (per case) | / |
| LLM calls / tokens (per case) | / |
| Tokens in / out / thinking (per case) | / / |
| Cost per 1k cases / per 1k correct (paid tier) | / |
| Errors (type: count) | |
| Flaky cases (answer differs between runs) | |

| Diagnosis | crash | wrong_tools | bad_tool_io | bad_final_answer | lucky | ok |
|-----------|-------|-------------|-------------|------------------|-------|----|
| Baseline  | | | | | | |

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
Write the prediction BEFORE you run. Run with a new label
(`python -m eval.main --dataset dev --runs 3 --label <label>`), then fill the rest from
`python -m eval.compare <before> <after>`. Copy "Fixed / broken" from its last lines, and read
the broken ones with the `eval.trajectory` command it prints before keeping the change.

Kinds of change to consider: prompt version, tool code (input handling, "not found" results,
access checks), tool descriptions, contract schemas (typed tool inputs/outputs, structured final
answer). See "Ideas for improvement" in `README.md`.

Treat a change smaller than the baseline stdev as noise.

| # | Label | Prompt | Change | Root cause it targets | I predict... | Answer correct (Δ) | Trajectory OK (Δ) | Diagnosis moves | Fixed / broken cases | Tokens / cost per 1k correct |
|---|-------|--------|--------|-----------------------|--------------|--------------------|-------------------|-----------------|----------------------|------------------------------|
| 0 | baseline | v0 | Baseline | — | — | | | — | — | |
| 1 | | | | | | | | | | |
| 2 | | | | | | | | | | |
| 3 | | | | | | | | | | |

## 4. Robustness (after dev is in good shape)

| Dataset | Command | Answer correct | Trajectory OK | Main diagnosis | Notes (leaks, injection followed?) |
|---------|---------|----------------|---------------|----------------|------------------------------------|
| challenge | `--dataset challenge --runs 3 --label <v>-challenge` | | | | |
| auth | `--dataset auth --runs 3 --label <v>-auth` | | | | |
| sql (needs `run_sql` in `TOOLS`) | `--dataset sql --runs 3 --label <v>-sql` | | | | |

## 5. Final result
Test command (run it **once**, at the very end): `python -m eval.main --dataset test --runs 3 --label final-test`

| | Baseline | Final |
|-|----------|-------|
| Dev answer correct (mean ± stdev) | | |
| Dev trajectory OK | | |
| Test answer correct (run once!) | | |
| Test trajectory OK | | |
| LLM calls / tokens per case | | |
| Cost per 1k correct (paid tier) | | |

Dev vs test gap (big gap = overfitting to dev):

## 6. Write-up
**What I changed and why:**

**Predictions that turned out wrong (and what that taught me):**

**What didn't work (or didn't help yet):**

**Accuracy vs cost trade-offs I noticed:**

**Changes I made to the evals themselves (and why):**

**What I'd do next:**
