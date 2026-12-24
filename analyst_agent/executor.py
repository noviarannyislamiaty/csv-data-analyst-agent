"""Execute a validated Plan against a pandas DataFrame using a fixed tool set."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import charts
from .guardrails import (MAX_GROUPS, MAX_RESULT_ROWS, GuardrailError, UnknownColumnError,
                         UnknownValueError)
from .plan import (ComparePeriods, Correlation, DescribeSchema, Filter, GroupbyAggregate, Plan,
                   PlotBar, PlotLine, TimeSeriesResample, TopN)

FREQ_ALIAS = {"D": "D", "W": "W-MON", "M": "MS", "Q": "QS", "Y": "YS"}
FREQ_LABEL = {"D": "%Y-%m-%d", "W": "%Y-%m-%d", "M": "%Y-%m", "Q": None, "Y": "%Y"}


@dataclass
class ExecutionResult:
    kind: str                         # schema | scalar | table | timeseries | comparison | correlation
    table: pd.DataFrame | None = None
    value: Any = None                 # scalar, or primary number
    value_column: str | None = None
    label_columns: list[str] = field(default_factory=list)
    metric: str | None = None
    agg: str | None = None
    filters: list[str] = field(default_factory=list)
    rows_considered: int = 0
    chart_path: str | None = None
    notes: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def primary(self) -> Any:
        """A compact, comparable form of the answer (used by evaluation and the API)."""
        if self.kind == "scalar":
            return float(self.value)
        if self.kind == "correlation":
            return float(self.value) if self.value is not None else None
        if self.kind == "comparison" and not self.label_columns:
            return dict(self.extra["summary"])
        if self.kind in ("table", "timeseries", "comparison") and self.table is not None:
            vc = self.value_column
            keys = self.table[self.label_columns].astype(str).agg(" | ".join, axis=1)
            return {k: float(v) for k, v in zip(keys, self.table[vc])}
        return None

    def top_label(self) -> str | None:
        if self.kind in ("table",) and self.table is not None and len(self.table):
            return " | ".join(str(self.table.iloc[0][c]) for c in self.label_columns)
        return None


class Executor:
    def __init__(self, df: pd.DataFrame, output_dir: str | Path = "outputs/charts",
                 date_columns: list[str] | None = None):
        self.df = df
        self.output_dir = Path(output_dir)
        self.date_columns = date_columns or [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

    # ---------- column helpers ----------
    def resolve(self, name: str) -> str:
        if name in self.df.columns:
            return name
        for c in self.df.columns:
            if c.lower() == name.lower().strip().replace(" ", "_"):
                return c
        raise UnknownColumnError(name, list(self.df.columns))

    def _numeric(self, col: str) -> None:
        if not pd.api.types.is_numeric_dtype(self.df[col]):
            raise GuardrailError("bad_metric", f"Column '{col}' is not numeric, so it can't be summed or averaged. "
                                 f"Try counting it instead.")

    # ---------- main loop ----------
    def run(self, plan: Plan, question: str = "") -> ExecutionResult:
        if plan.refusal:
            raise GuardrailError("refused", plan.refusal)
        work = self.df
        res: ExecutionResult | None = None
        filters: list[str] = []
        for step in plan.steps:
            if isinstance(step, DescribeSchema):
                res = self._describe()
            elif isinstance(step, Filter):
                work, desc = self._filter(work, step)
                filters.extend(desc)
                if work.empty:
                    raise GuardrailError("empty_result", "No rows match those filters: "
                                         + "; ".join(filters) + ".")
            elif isinstance(step, GroupbyAggregate):
                res = self._groupby(work, step)
            elif isinstance(step, TopN):
                res = self._top_n(res, step)
            elif isinstance(step, TimeSeriesResample):
                res = self._resample(work, step)
            elif isinstance(step, ComparePeriods):
                res = self._compare(work, step)
            elif isinstance(step, Correlation):
                res = self._corr(work, step)
            elif isinstance(step, (PlotBar, PlotLine)):
                if res is None or res.table is None or res.kind in ("schema", "scalar", "correlation"):
                    raise GuardrailError("bad_plan", "Nothing chartable to plot (need a table or time series).")
                title = step.title or question or "Chart"
                path = self.output_dir / f"{_slug(title)}.png"
                if isinstance(step, PlotBar):
                    res.chart_path = str(charts.plot_bar(res, title, path))
                else:
                    res.chart_path = str(charts.plot_line(res, title, path))
        if res is None:
            raise GuardrailError("bad_plan", "The plan only filtered the data; it never computed an answer.")
        res.filters = filters
        res.rows_considered = len(work)
        if res.table is not None and len(res.table) > MAX_RESULT_ROWS:
            res.notes.append(f"Result truncated to the first {MAX_RESULT_ROWS} of {len(res.table)} rows.")
            res.table = res.table.head(MAX_RESULT_ROWS).reset_index(drop=True)
        return res

    # ---------- tools ----------
    def _describe(self) -> ExecutionResult:
        rows = []
        for c in self.df.columns:
            s = self.df[c]
            kind = ("date" if c in self.date_columns else "number" if pd.api.types.is_numeric_dtype(s) else "text")
            ex = s.iloc[0]
            ex = ex.strftime("%Y-%m-%d") if isinstance(ex, pd.Timestamp) else ex
            rows.append({"column": c, "type": kind, "distinct_values": int(s.nunique()), "example": str(ex)})
        return ExecutionResult(kind="schema", table=pd.DataFrame(rows), value=len(self.df),
                               label_columns=["column"], value_column="distinct_values")

    def _coerce(self, col: str, value):
        s = self.df[col]
        if col in self.date_columns:
            return pd.Timestamp(value)
        if pd.api.types.is_numeric_dtype(s):
            try:
                return float(value)
            except (TypeError, ValueError):
                raise GuardrailError("bad_value", f"'{value}' is not a number, but '{col}' is numeric.")
        # categorical text: match case-insensitively against existing values
        uniques = [str(u) for u in s.dropna().unique()]
        lookup = {u.lower(): u for u in uniques}
        key = str(value).lower().strip()
        if key not in lookup:
            raise UnknownValueError(col, value, uniques)
        return lookup[key]

    def _filter(self, work: pd.DataFrame, step: Filter):
        desc = []
        mask = pd.Series(True, index=work.index)
        for cond in step.conditions:
            col = self.resolve(cond.column)
            s = work[col]
            if cond.op == "in":
                vals = [self._coerce(col, v) for v in cond.value]
                m = s.isin(vals)
                desc.append(f"{col} in {', '.join(map(_fmt_val, vals))}")
            elif cond.op == "between":
                lo, hi = (self._coerce(col, v) for v in cond.value)
                m = (s >= lo) & (s <= hi)  # inclusive on both ends
                desc.append(f"{col} between {_fmt_val(lo)} and {_fmt_val(hi)}")
            else:
                v = self._coerce(col, cond.value)
                m = {"==": s == v, "!=": s != v, ">": s > v, ">=": s >= v, "<": s < v, "<=": s <= v}[cond.op]
                desc.append(f"{col} {cond.op} {_fmt_val(v)}")
            mask &= m
        return work[mask], desc

    def _metric_series(self, work: pd.DataFrame, metric: str, agg: str) -> str:
        col = self.resolve(metric)
        if agg not in ("count", "nunique"):
            self._numeric(col)
        return col

    def _groupby(self, work: pd.DataFrame, step: GroupbyAggregate) -> ExecutionResult:
        metric = self._metric_series(work, step.metric, step.agg)
        by = list(dict.fromkeys(self.resolve(b) for b in step.by))  # dedupe, keep order
        if metric in by:
            raise GuardrailError("bad_plan", f"Can't group by '{metric}' and aggregate it at the same time.")
        vname = f"{step.agg}_{metric}"
        if not by:
            val = work[metric].agg(step.agg)
            return ExecutionResult(kind="scalar", value=float(val), metric=metric, agg=step.agg,
                                   value_column=vname)
        n_groups = work.groupby(by).ngroups
        if n_groups > MAX_GROUPS:
            raise GuardrailError("too_many_groups", f"Grouping by {', '.join(by)} gives {n_groups} groups "
                                 f"(limit {MAX_GROUPS}). Add a filter or group by fewer columns.")
        t = work.groupby(by, observed=True)[metric].agg(step.agg).reset_index(name=vname)
        t = t.sort_values(vname, ascending=False, kind="mergesort").reset_index(drop=True)
        return ExecutionResult(kind="table", table=t, value_column=vname, label_columns=by,
                               metric=metric, agg=step.agg, value=float(t[vname].sum()))

    def _top_n(self, res: ExecutionResult | None, step: TopN) -> ExecutionResult:
        if res is None or res.table is None or res.kind not in ("table", "comparison", "timeseries"):
            raise GuardrailError("bad_plan", "top_n needs a grouped table or time series before it.")
        if res.kind == "comparison" and not res.label_columns:
            raise GuardrailError("bad_plan", "top_n can't rank a two-row period comparison.")
        if res.kind == "timeseries":
            res.kind = "table"
        t = res.table.sort_values(res.value_column, ascending=step.ascending, kind="mergesort")
        res.extra["total_groups"] = len(t)
        res.extra["group_total"] = float(t[res.value_column].sum())
        res.extra["ascending"] = step.ascending
        res.table = t.head(step.n).reset_index(drop=True)
        return res

    def _resample(self, work: pd.DataFrame, step: TimeSeriesResample) -> ExecutionResult:
        dcol = self.resolve(step.date_column)
        if dcol not in self.date_columns:
            raise GuardrailError("bad_column", f"'{dcol}' is not a date column.")
        metric = self._metric_series(work, step.metric, step.agg)
        s = work.set_index(dcol)[metric].resample(FREQ_ALIAS[step.freq]).agg(step.agg)
        if step.agg in ("sum", "count", "nunique"):
            s = s.fillna(0)
        t = s.reset_index()
        vname = f"{step.agg}_{metric}"
        t.columns = ["period", vname]
        if step.freq == "Q":
            t["period"] = t["period"].dt.to_period("Q").astype(str)
        else:
            t["period"] = t["period"].dt.strftime(FREQ_LABEL[step.freq])
        return ExecutionResult(kind="timeseries", table=t, value_column=vname, label_columns=["period"],
                               metric=metric, agg=step.agg, extra={"freq": step.freq})

    def _period_mask(self, s: pd.Series, period: tuple[str, str]) -> pd.Series:
        lo, hi = pd.Timestamp(period[0]), pd.Timestamp(period[1])
        return (s >= lo) & (s <= hi)

    def _compare(self, work: pd.DataFrame, step: ComparePeriods) -> ExecutionResult:
        dcol = self.resolve(step.date_column)
        metric = self._metric_series(work, step.metric, step.agg)
        a = work[self._period_mask(work[dcol], step.period_a)]
        b = work[self._period_mask(work[dcol], step.period_b)]
        la, lb = step.label_a, step.label_b
        if step.by:
            by = self.resolve(step.by)
            ga = a.groupby(by)[metric].agg(step.agg)
            gb = b.groupby(by)[metric].agg(step.agg)
            t = pd.concat([ga.rename(la), gb.rename(lb)], axis=1).fillna(0).reset_index()
            t = t.rename(columns={"index": by})
            t["change"] = t[lb] - t[la]
            t["pct_change"] = np.where(t[la] != 0, t["change"] / t[la] * 100, np.nan)
            t = t.sort_values("pct_change", ascending=False, kind="mergesort").reset_index(drop=True)
            return ExecutionResult(kind="comparison", table=t, value_column="pct_change", label_columns=[by],
                                   metric=metric, agg=step.agg, extra={"label_a": la, "label_b": lb})
        va = float(a[metric].agg(step.agg)) if len(a) else 0.0
        vb = float(b[metric].agg(step.agg)) if len(b) else 0.0
        change = vb - va
        pct = (change / va * 100) if va else float("nan")
        t = pd.DataFrame({"period": [la, lb], f"{step.agg}_{metric}": [va, vb]})
        return ExecutionResult(kind="comparison", table=t, value_column=f"{step.agg}_{metric}",
                               label_columns=[], metric=metric, agg=step.agg, value=pct,
                               extra={"label_a": la, "label_b": lb,
                                      "summary": {"a": va, "b": vb, "change": change, "pct_change": pct}})

    def _corr(self, work: pd.DataFrame, step: Correlation) -> ExecutionResult:
        cols = [self.resolve(c) for c in step.columns]
        for c in cols:
            self._numeric(c)
        m = work[cols].corr(method=step.method)
        val = float(m.iloc[0, 1]) if len(cols) == 2 else None
        t = m.reset_index().rename(columns={"index": "column"})
        return ExecutionResult(kind="correlation", table=t, value=val, label_columns=["column"],
                               value_column=cols[1], extra={"columns": cols, "method": step.method,
                                                             "n": int(work[cols].dropna().shape[0])})


def _fmt_val(v) -> str:
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return str(v)


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (s[:60] or "chart").strip("-")
