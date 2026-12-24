# AI Data Analyst Agent: Ask a CSV, Get Charts

A read-only analyst agent that answers plain-English questions about a sales CSV with a
number-citing answer, a result table and (when asked) a PNG chart. Built as a portfolio
project for **Brindlewood Outdoor Supply**, a *fictional* outdoor-gear retailer. All data
is synthetic and generated from a fixed seed.

## Client problem

Brindlewood's store and category managers wanted answers like *"Which store had the highest
profit in Q3 2025?"* or *"Compare revenue 2024 vs 2025 by category"* without waiting for the
one analyst who knows pandas. Two hard constraints:

1. **No arbitrary code execution.** An "LLM writes pandas code and we `exec()` it" design was off the table.
2. **Answers must be checkable.** Every answer has to cite the numbers it is based on, and the
   team wanted an accuracy figure before trusting it.

## Solution

The question is turned into a small **JSON plan** made of whitelisted tool calls, the plan is
validated with **pydantic**, and only then executed against pandas.

| Tool | What it does |
|---|---|
| `describe_schema` | columns, types, distinct counts, examples |
| `filter` | `== != > >= < <= in between` on any column (dates and categorical values are checked) |
| `groupby_aggregate` | sum / mean / median / count / nunique / min / max, 0-3 group columns |
| `top_n` | rank a grouped table or time series (ascending or descending) |
| `time_series_resample` | daily / weekly / monthly / quarterly / yearly |
| `compare_periods` | period A vs period B, overall or per group, with absolute and % change |
| `correlation` | Pearson or Spearman between numeric columns |
| `plot_bar`, `plot_line` | static PNG charts saved to `outputs/charts/` |

Two planners produce the **same** plan schema:

* **Rule-based planner (default, offline, deterministic).** Keyword rules, synonym tables
  (`sales -> revenue`, `shop -> store`, ...), value detection from the CSV itself (`Camping`,
  `West`, `In-Store`), date parsing (`2025`, `Q3 2025`, `March 2025`, `H1 2025`), and fuzzy
  column matching with `difflib` (`regoin -> region`). Used by the demo, tests and evaluation.
* **LLM planner adapter (optional, UNTESTED against a live API).** `analyst_agent/llm_planner.py`
  sends the plan JSON schema + column list to the Anthropic Messages API over `httpx` and
  validates the returned JSON with the same pydantic model. Only its prompt building and
  response parsing are tested, using canned responses through `httpx.MockTransport`.

### Architecture

```
 question ──► guardrails (length, unsafe words) ──► refusal
                 │
                 ▼
          Planner (rule-based | LLM adapter)
                 │  JSON plan
                 ▼
          pydantic Plan validation  ── invalid ──► error "invalid_plan"
                 │
                 ▼
   ┌──────► Executor (whitelisted tools on pandas, read-only)
   │             │ GuardrailError (unknown column/value, too many groups, empty result)
   │  repair     ▼
   └─────── agent loop (max 3 iterations; planner.repair() uses executor suggestions)
                 │ ExecutionResult
                 ▼
          Narrator (deterministic templates, cites numbers) ──► answer + table + chart PNG
                 │
        ┌────────┴─────────┐
      CLI               FastAPI (/ask, /schema, /health, /charts/{png})
```

### Guardrails

* Read-only: requests to delete/drop/update data, run code (`import os`, `exec(`, dunder names),
  or send/upload data are refused before planning.
* Out-of-scope questions (no metric, no data intent) are refused with a clear message.
* Unknown columns -> error that lists available columns and "did you mean" suggestions; close
  misspellings are auto-repaired by the agent loop and the fix is recorded in `notes`.
* Unknown categorical values (e.g. "the Narnia region") -> error with suggestions.
* Limits: questions <= 500 chars, plans <= 8 steps, `top_n` <= 50, results truncated to 50 rows,
  group-bys > 500 groups refused, CSVs > 2,000,000 rows refused, plot steps must be last.
* Unexpected exceptions are caught and returned as `internal_error` (no stack traces to callers).

## Project layout

```
analyst_agent/   plan.py (schema) planner.py executor.py charts.py narrator.py guardrails.py
                 agent.py llm_planner.py api.py cli.py
data/            generate_data.py (seed 42) + brindlewood_sales.csv (6,000 synthetic orders, 2024-2025)
eval/            golden.py (41 golden questions, expected answers computed independently)
                 paraphrase.py (12 unseen-wording questions)  run_eval.py
outputs/         demo_results.md/.json, eval_report.json, charts/*.png
tests/           110 pytest tests
```

## How to run

Python 3.13 with numpy, pandas, matplotlib, fastapi, httpx, pydantic, pytest.

```bash
python3 -m pytest -q                                   # run the tests (from the project root)
python3 data/generate_data.py                          # regenerate the synthetic CSV (identical output)
python3 -m analyst_agent.cli ask "Chart total revenue by region in 2025"
python3 -m analyst_agent.cli ask "Top 5 products by profit" --json
python3 -m analyst_agent.cli repl                      # interactive
python3 -m analyst_agent.cli demo                      # writes outputs/demo_results.md + charts
python3 -m analyst_agent.cli eval                      # writes outputs/eval_report.json
python3 -m analyst_agent.cli --csv other.csv ask "..." # any CSV with an order_date column
python3 -m uvicorn analyst_agent.api:app --port 8000   # API (needs uvicorn)
#   curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"profit by store"}'
ANTHROPIC_API_KEY=... python3 -m analyst_agent.cli --llm ask "..."   # optional, UNTESTED live path
```

## Measured demo results

All numbers below come from running the code on the committed synthetic CSV
(`outputs/demo_results.md`, `outputs/eval_report.json`).

**Evaluation**

| Set | Result |
|---|---|
| Golden set (41 questions: 14 scalar, 7 top-label, 10 table/time series, 4 period comparisons, 4 refusals, 2 guardrail errors) | **41 / 41 correct (100%)** |
| Paraphrase set (12 questions in wording the rules were not built around) | **8 / 12 correct (66.7%)** |
| Test suite | 110 passed (~5 s) |
| Planning + execution time | ~3 ms per question on average (41 golden questions in 0.13 s, no charts) |

Expected answers in `eval/golden.py` are plain pandas expressions on the raw CSV and do not
import the agent. The golden set was written while the rules were developed, so 100% there
shows the planner is correct on those phrasings, not that it generalises. The paraphrase set
was written after the rules were frozen and was not used for tuning; its four failures are
listed below.

**Demo answers (excerpt)**

* *"What was total revenue in 2025?"* -> $807,607.64 over 3,117 orders.
* *"Chart total revenue by region in 2025"* -> West leads with $217,084.82 (26.9% of total);
  chart `outputs/charts/total-revenue-by-region-2025.png`.
* *"Compare revenue 2024 vs 2025 by category as a chart"* -> Hiking +11.9%
  ($192,597.73 -> $215,531.08), Water Sports -3.6%; chart
  `outputs/charts/total-revenue-by-category-2024-vs-2025.png`.
* *"Show the monthly revenue trend"* -> peak 2025-07 at $99,378.83, low 2024-01 at $39,498.17;
  chart `outputs/charts/total-revenue-monthly.png`.
* *"What is the correlation between discount and units?"* -> Pearson r = 0.334 (moderate positive).
* *"Revenue by regoin"* -> fuzzy-matched to `region`; *"Revenue by flavor"* -> unknown-column
  error listing real columns; *"Delete all rows..."* and *"What's the weather..."* -> refused.

## What is tested / not tested

**Tested (pytest, offline):**
* Data generator determinism (regenerating matches the committed CSV) and data sanity.
* Plan schema validation: unknown tools, extra fields, bad aggregations, bounds, plot-last rule.
* Every executor tool against independent pandas calculations; guardrail errors (unknown
  column/value, non-numeric metric, empty result, too many groups, row truncation, input row limit).
* Rule-based planner mappings (synonyms, fuzzy typos, dates, quarters, months, top/bottom N,
  frequencies, comparisons, correlation, counts, distinct counts).
* Agent loop: repair of a misspelled column, error when repair isn't possible, invalid plans.
* Narrative formatting and number citation; FastAPI endpoints via `TestClient` (including
  chart download and path-traversal rejection); CLI in-process and as a subprocess from another directory.
* Golden evaluation must stay at 100%.
* LLM adapter: prompt contents, JSON extraction, rejection of non-whitelisted tools, refusal
  passthrough, end-to-end with a mocked HTTP transport.

**Not tested:**
* The LLM planner against a real API (no key was used; model name and accuracy of an LLM
  planner are unmeasured). `ANALYST_LLM_MODEL` sets the model name.
* Running under uvicorn in a real server process (the API is tested only via `TestClient`).
* Real client data, CSVs with very different schemas (the planner's synonym tables are tuned to
  a sales/orders layout; other columns are usable by their own names), non-English questions.
* Known paraphrase failures: "How much money did we bring in" (no metric word), "Where did we
  make the most profit" ("where" not treated as a region ranking), "3 weakest categories"
  (number before "weakest" not parsed), "How did profit change between 2024 and 2025" ("change
  between" not treated as a comparison).
* Chart appearance is checked by eye only (tests check that valid PNG files are written).
* "last year" / "this year" mean the latest year in the data (2025), not the calendar year.
