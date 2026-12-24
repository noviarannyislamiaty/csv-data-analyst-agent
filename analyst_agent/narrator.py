"""Turn an ExecutionResult into a short, number-citing narrative answer (deterministic templates)."""
from __future__ import annotations

import math

from .executor import ExecutionResult

MONEY = {"revenue", "profit", "cost", "unit_price"}
AGG_WORD = {"sum": "total", "mean": "average", "median": "median", "count": "number of", "nunique": "number of distinct",
            "max": "maximum", "min": "minimum"}


def fmt_value(v: float, metric: str | None, agg: str | None) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if agg in ("count", "nunique"):
        return f"{int(round(v)):,}"
    if metric in MONEY:
        return f"${v:,.2f}"
    if metric == "discount":
        return f"{v * 100:.2f}%" if agg != "sum" else f"{v:,.2f}"
    if metric == "units" and agg in ("sum", "max", "min"):
        return f"{int(round(v)):,}"
    return f"{v:,.2f}"


def metric_phrase(metric: str | None, agg: str | None) -> str:
    m = "orders" if metric == "order_id" else (metric or "value").replace("_", " ")
    if agg == "count" and metric == "order_id":
        return "number of orders"
    return f"{AGG_WORD.get(agg, agg)} {m}"


def _scope(res: ExecutionResult) -> str:
    return f" (filters: {'; '.join(res.filters)})" if res.filters else ""


def narrate(res: ExecutionResult) -> str:
    k = res.kind
    if k == "schema":
        cols = ", ".join(f"{r.column} ({r.type})" for r in res.table.itertuples())
        return f"The dataset has {res.value:,} rows and {len(res.table)} columns: {cols}."
    mp = metric_phrase(res.metric, res.agg)
    if k == "scalar":
        return (f"The {mp} is {fmt_value(res.value, res.metric, res.agg)}{_scope(res)}, "
                f"based on {res.rows_considered:,} orders.")
    if k == "correlation":
        a, b = res.extra["columns"][:2]
        r = res.value
        strength = ("very weak" if abs(r) < 0.1 else "weak" if abs(r) < 0.3 else "moderate" if abs(r) < 0.5
                    else "strong")
        direction = "positive" if r > 0 else "negative"
        return (f"The {res.extra['method'].title()} correlation between {a} and {b} is {r:.3f} "
                f"({strength} {direction}){_scope(res)}, across {res.extra['n']:,} orders. "
                f"Correlation does not prove one causes the other.")
    if k == "comparison":
        la, lb = res.extra["label_a"], res.extra["label_b"]
        if not res.label_columns:
            s = res.extra["summary"]
            pct = s["pct_change"]
            pct_txt = "n/a" if math.isnan(pct) else f"{pct:+.1f}%"
            return (f"The {mp} was {fmt_value(s['a'], res.metric, res.agg)} in {la} and "
                    f"{fmt_value(s['b'], res.metric, res.agg)} in {lb}: a change of "
                    f"{fmt_value(s['change'], res.metric, res.agg) if s['change'] >= 0 else '-' + fmt_value(-s['change'], res.metric, res.agg)}"
                    f" ({pct_txt}){_scope(res)}.")
        t = res.table
        by = res.label_columns[0]
        best, worst = t.iloc[0], t.iloc[-1]
        return (f"{mp.capitalize()} by {by}, {la} vs {lb}{_scope(res)}: highest change was {best[by]} "
                f"({best['pct_change']:+.1f}%, {fmt_value(best[la], res.metric, res.agg)} -> "
                f"{fmt_value(best[lb], res.metric, res.agg)}); lowest was {worst[by]} "
                f"({worst['pct_change']:+.1f}%, {fmt_value(worst[la], res.metric, res.agg)} -> "
                f"{fmt_value(worst[lb], res.metric, res.agg)}).")
    if k == "timeseries":
        t, vc = res.table, res.value_column
        if t.empty:
            return "No data in that period."
        i_max, i_min = t[vc].idxmax(), t[vc].idxmin()
        first, last = t.iloc[0], t.iloc[-1]
        return (f"{mp.capitalize()} per period{_scope(res)}: {len(t)} periods from {first['period']} to "
                f"{last['period']}. Highest was {t.loc[i_max, 'period']} at {fmt_value(t.loc[i_max, vc], res.metric, res.agg)}; "
                f"lowest was {t.loc[i_min, 'period']} at {fmt_value(t.loc[i_min, vc], res.metric, res.agg)}.")
    if k == "table":
        t, vc, lc = res.table, res.value_column, res.label_columns
        label = lambda row: " / ".join(str(row[c]) for c in lc)  # noqa: E731
        first = t.iloc[0]
        total = res.extra.get("group_total", float(t[vc].sum()))
        ranked = "ascending" if res.extra.get("ascending") else "descending"
        share = ""
        if res.agg in ("sum", "count") and total:
            share = f" ({first[vc] / total * 100:.1f}% of the total)"
        head = (f"{'Lowest' if res.extra.get('ascending') else 'Highest'} {mp} by {' & '.join(lc)}{_scope(res)}: "
                f"{label(first)} with {fmt_value(first[vc], res.metric, res.agg)}{share}.")
        if len(t) > 1:
            rest = "; ".join(f"{label(r)} {fmt_value(r[vc], res.metric, res.agg)}" for _, r in t.iloc[1:5].iterrows())
            head += f" Next ({ranked}): {rest}."
        if "total_groups" in res.extra:
            head += f" Showing {len(t)} of {res.extra['total_groups']} groups."
        return head
    return "Done."
