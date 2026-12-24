"""The agent loop: plan -> validate -> execute -> (repair on recoverable error) -> narrate."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from .executor import ExecutionResult, Executor
from .guardrails import MAX_INPUT_ROWS, GuardrailError
from .narrator import narrate
from .plan import Plan
from .planner import RuleBasedPlanner

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = PROJECT_ROOT / "data" / "brindlewood_sales.csv"
DEFAULT_CHART_DIR = PROJECT_ROOT / "outputs" / "charts"


def load_csv(path: str | Path, date_column: str = "order_date") -> pd.DataFrame:
    df = pd.read_csv(path, nrows=MAX_INPUT_ROWS + 1)
    if len(df) > MAX_INPUT_ROWS:
        raise GuardrailError("too_many_rows", f"CSV has more than {MAX_INPUT_ROWS:,} rows; refusing to load.")
    if date_column in df.columns:
        df[date_column] = pd.to_datetime(df[date_column])
    return df


@dataclass
class AgentResponse:
    question: str
    status: str                       # ok | refused | error
    answer: str
    plan: dict | None = None
    table: list[dict] = field(default_factory=list)
    primary: Any = None
    top_label: str | None = None
    chart_path: str | None = None
    notes: list[str] = field(default_factory=list)
    error_kind: str | None = None
    suggestions: list[str] = field(default_factory=list)
    iterations: int = 0
    planner: str = ""

    def to_dict(self) -> dict:
        def clean(o):
            if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
                return None
            if isinstance(o, dict):
                return {k: clean(v) for k, v in o.items()}
            if isinstance(o, list):
                return [clean(v) for v in o]
            return o
        return clean(self.__dict__.copy())


class AnalystAgent:
    def __init__(self, df: pd.DataFrame | None = None, csv_path: str | Path | None = None,
                 planner=None, chart_dir: str | Path = DEFAULT_CHART_DIR, max_iterations: int = 3):
        if df is None:
            df = load_csv(csv_path or DEFAULT_CSV)
        self.df = df
        self.planner = planner or RuleBasedPlanner(df)
        self.executor = Executor(df, output_dir=chart_dir)
        self.max_iterations = max_iterations

    def ask(self, question: str) -> AgentResponse:
        pname = getattr(self.planner, "name", type(self.planner).__name__)
        try:
            plan = self.planner.plan(question)
            if not isinstance(plan, Plan):
                plan = Plan.model_validate(plan)
        except ValidationError as e:
            return AgentResponse(question, "error", f"The planner produced an invalid plan: {e.errors()[0]['msg']}",
                                 error_kind="invalid_plan", planner=pname)
        except GuardrailError as e:
            return AgentResponse(question, "error", e.message, error_kind=e.kind, planner=pname)
        if plan.refusal:
            return AgentResponse(question, "refused", plan.refusal, plan=plan.model_dump(), planner=pname,
                                 error_kind="refused")
        last_err: GuardrailError | None = None
        for it in range(1, self.max_iterations + 1):
            try:
                res: ExecutionResult = self.executor.run(plan, question)
            except GuardrailError as e:
                last_err = e
                repaired = self.planner.repair(plan, e) if hasattr(self.planner, "repair") else None
                if repaired is None:
                    return AgentResponse(question, "error", e.message, plan=plan.model_dump(), error_kind=e.kind,
                                         suggestions=e.suggestions, iterations=it, planner=pname)
                plan = repaired
                continue
            except Exception as e:  # never leak a stack trace to the caller
                return AgentResponse(question, "error", f"Internal error while executing the plan: {type(e).__name__}.",
                                     plan=plan.model_dump(), error_kind="internal_error", iterations=it,
                                     planner=pname)
            table = []
            if res.table is not None:
                t = res.table.copy()
                for c in t.columns:
                    if pd.api.types.is_float_dtype(t[c]):
                        t[c] = t[c].round(4)
                table = t.to_dict(orient="records")
            return AgentResponse(question, "ok", narrate(res), plan=plan.model_dump(), table=table,
                                 primary=res.primary(), top_label=res.top_label(), chart_path=res.chart_path,
                                 notes=plan.notes + res.notes, iterations=it, planner=pname)
        return AgentResponse(question, "error", last_err.message if last_err else "Could not answer.",
                             plan=plan.model_dump(), error_kind=getattr(last_err, "kind", "unknown"),
                             iterations=self.max_iterations, planner=pname)
