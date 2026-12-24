"""Deterministic offline planner: plain-English question -> validated JSON Plan.

No LLM, no network. It uses keyword rules, synonym tables and fuzzy matching
(difflib) against the CSV's own column names and categorical values. Because it
is deterministic it is what the demo, the tests and the evaluation use.
"""
from __future__ import annotations

import calendar
import difflib
import re
from dataclasses import dataclass, field

import pandas as pd

from .guardrails import (BLOCKED_PATTERNS, MAX_QUESTION_CHARS, REFUSAL_OUT_OF_SCOPE, REFUSAL_UNSAFE)
from .plan import Plan

METRIC_SYNONYMS = {
    "revenue": ["revenue", "sales", "turnover", "income", "takings"],
    "profit": ["profit", "profits", "earnings"],
    "units": ["units", "unit sales", "quantity", "quantities", "items sold", "volume"],
    "discount": ["discount", "discounts", "discount rate"],
    "unit_price": ["unit price", "unit prices", "price", "prices", "selling price"],
    "cost": ["cost", "costs", "cogs"],
}
DIM_SYNONYMS = {
    "region": ["region", "regions", "area", "areas", "territory"],
    "store": ["store", "stores", "shop", "shops", "location", "locations", "branch", "branches"],
    "category": ["category", "categories", "department", "departments", "product line"],
    "product": ["product", "products", "item", "items", "sku", "skus"],
    "channel": ["channel", "channels", "sales channel"],
    "customer_type": ["customer type", "customer types", "customer segment", "segment", "segments",
                      "customer_type"],
}
TIME_WORDS = {
    "D": ["daily", "per day", "by day", "each day"],
    "W": ["weekly", "per week", "by week", "each week"],
    "M": ["monthly", "per month", "by month", "each month", "month by month", "month"],
    "Q": ["quarterly", "per quarter", "by quarter", "each quarter", "quarter"],
    "Y": ["yearly", "annual", "annually", "per year", "by year", "each year"],
}
SCHEMA_PATTERNS = [r"\bwhat (columns|fields)\b", r"\bwhich (columns|fields)\b", r"\bschema\b",
                   r"\bdescribe (the )?(data|dataset|file|csv|table)\b", r"\bwhat data\b",
                   r"\bwhat can i ask\b", r"\blist (the )?(columns|fields)\b"]
CHART_WORDS = r"\b(chart|plot|graph|visuali[sz]e|visual|draw)\b"
DESC_WORDS = r"\b(lowest|least|worst|bottom|smallest|fewest|weakest)\b"
RANK_WORDS = (r"\b(top|bottom|best|worst|highest|lowest|most|least|largest|smallest|biggest|leading|"
              r"strongest|weakest|fewest|best-selling|best selling|rank|ranking)\b")
NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10}
MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
MONTHS.pop("may", None)
MONTHS["may"] = 5
STOPWORDS = {"the", "a", "an", "of", "for", "in", "on", "and", "or", "to", "by", "per", "with", "what", "which",
             "is", "was", "were", "are", "how", "much", "many", "me", "show", "give", "total", "each", "did",
             "do", "does", "our", "we", "between", "vs", "versus", "compare", "from", "than", "that", "has",
             "had", "have", "top", "last", "this", "year", "all", "chart", "plot", "graph", "please"}


@dataclass
class Period:
    start: str
    end: str
    label: str


@dataclass
class Parsed:
    metrics: list[str] = field(default_factory=list)
    dims: list[str] = field(default_factory=list)
    unknown_dims: list[str] = field(default_factory=list)
    values: dict[str, list[str]] = field(default_factory=dict)
    periods: list[Period] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class RuleBasedPlanner:
    """Maps questions onto the safe tool set. `plan()` always returns a valid Plan."""

    name = "rule-based"

    def __init__(self, df: pd.DataFrame, date_column: str = "order_date", id_column: str = "order_id"):
        self.df = df
        self.date_column = date_column
        self.id_column = id_column
        self.columns = list(df.columns)
        self.metrics = {m: syn for m, syn in METRIC_SYNONYMS.items() if m in df.columns}
        for c in df.columns:  # any extra numeric column is usable by its own name
            if pd.api.types.is_numeric_dtype(df[c]) and c not in self.metrics:
                self.metrics[c] = [c, c.replace("_", " ")]
        self.dims = {d: syn for d, syn in DIM_SYNONYMS.items() if d in df.columns}
        for c in df.columns:
            if (df[c].dtype == object or isinstance(df[c].dtype, pd.StringDtype)) and c not in self.dims \
                    and c != id_column and df[c].nunique() <= 200:
                self.dims[c] = [c, c.replace("_", " ")]
        self.values = {d: sorted(map(str, df[d].dropna().unique()), key=len, reverse=True) for d in self.dims}
        dates = pd.to_datetime(df[date_column]) if date_column in df.columns else None
        self.min_date = dates.min() if dates is not None else None
        self.max_date = dates.max() if dates is not None else None
        # vocabulary for fuzzy matching single misspelled words
        self._vocab: dict[str, tuple[str, str]] = {}
        for m, syns in self.metrics.items():
            for s in syns:
                if " " not in s:
                    self._vocab[s] = ("metric", m)
        for d, syns in self.dims.items():
            for s in syns:
                if " " not in s:
                    self._vocab[s] = ("dim", d)

    # ------------------------------------------------------------------ parsing
    def _fuzzy_fix(self, q: str, notes: list[str]) -> str:
        known = set(self._vocab) | STOPWORDS | set(MONTHS) | {v.lower() for vals in self.values.values()
                                                              for val in vals for v in val.split()}
        for syns in list(self.metrics.values()) + list(self.dims.values()):
            known.update(w for s in syns for w in s.split())
        out = []
        for tok in re.findall(r"[a-z_]+|[^a-z_]+", q):
            if re.fullmatch(r"[a-z_]{4,}", tok) and tok not in known:
                m = difflib.get_close_matches(tok, list(self._vocab), n=1, cutoff=0.8)
                if m:
                    notes.append(f"interpreted '{tok}' as '{m[0]}'")
                    tok = m[0]
            out.append(tok)
        return "".join(out)

    @staticmethod
    def _has(q: str, phrase: str) -> int:
        m = re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", q)
        return m.start() if m else -1

    def _find_metrics(self, q: str) -> list[str]:
        found = []
        for m, syns in self.metrics.items():
            pos = [self._has(q, s) for s in syns]
            pos = [p for p in pos if p >= 0]
            if pos:
                found.append((min(pos), m))
        # 'price' inside 'unit price' should not also count as a separate hit; dedupe by metric
        return [m for _, m in sorted(found)]

    def _find_dims(self, q: str) -> list[str]:
        found = []
        for d, syns in self.dims.items():
            pos = [p for p in (self._has(q, s) for s in syns) if p >= 0]
            if pos:
                found.append((min(pos), d))
        return [d for _, d in sorted(found)]

    def _find_values(self, q: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        taken: list[tuple[int, int]] = []
        for d, vals in self.values.items():
            for v in vals:
                p = self._has(q, v.lower())
                if p >= 0 and not any(a <= p < b for a, b in taken):
                    taken.append((p, p + len(v)))
                    out.setdefault(d, []).append(v)
        return out

    def _find_periods(self, q: str) -> list[Period]:
        periods: list[tuple[int, Period]] = []
        used: list[tuple[int, int]] = []

        def add(pos, end, p):
            if not any(a <= pos < b for a, b in used):
                used.append((pos, end))
                periods.append((pos, p))

        for m in re.finditer(r"\bq([1-4])\s*(?:of\s+)?(20\d\d)\b", q):
            qn, y = int(m.group(1)), int(m.group(2))
            start = pd.Timestamp(year=y, month=3 * qn - 2, day=1)
            end = start + pd.offsets.QuarterEnd(0)
            add(m.start(), m.end(), Period(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"), f"Q{qn} {y}"))
        month_re = "|".join(sorted(MONTHS, key=len, reverse=True))
        for m in re.finditer(rf"\b({month_re})\.?\s+(?:of\s+)?(20\d\d)\b", q):
            mo, y = MONTHS[m.group(1)], int(m.group(2))
            start = pd.Timestamp(year=y, month=mo, day=1)
            end = start + pd.offsets.MonthEnd(0)
            add(m.start(), m.end(), Period(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"),
                                           f"{calendar.month_name[mo]} {y}"))
        for m in re.finditer(r"\b(?:h([12])|(first|second) half(?: of)?)\s+(20\d\d)\b", q):
            half = int(m.group(1)) if m.group(1) else (1 if m.group(2) == "first" else 2)
            y = int(m.group(3))
            s, e = (f"{y}-01-01", f"{y}-06-30") if half == 1 else (f"{y}-07-01", f"{y}-12-31")
            add(m.start(), m.end(), Period(s, e, f"H{half} {y}"))
        for m in re.finditer(r"\b(20\d\d)\b", q):
            y = int(m.group(1))
            add(m.start(), m.end(), Period(f"{y}-01-01", f"{y}-12-31", str(y)))
        if self.max_date is not None:
            ly = self.max_date.year
            for phrase, y in (("latest year", ly), ("most recent year", ly), ("last year", ly),
                              ("this year", ly), ("previous year", ly - 1), ("prior year", ly - 1)):
                p = self._has(q, phrase)
                if p >= 0:
                    add(p, p + len(phrase), Period(f"{y}-01-01", f"{y}-12-31", str(y)))
        return [p for _, p in sorted(periods, key=lambda t: t[0])]

    def _unknown_dims(self, q: str, metrics: list[str], dims: list[str]) -> list[str]:
        known = set()
        for syns in list(self.metrics.values()) + list(self.dims.values()):
            known.update(s for s in syns)
        for words in TIME_WORDS.values():
            known.update(w.split()[-1] for w in words)
        unknown = []
        for m in re.finditer(r"\b(?:by|per|for each|broken down by|split by|grouped by)\s+([a-z_]+)", q):
            w = m.group(1)
            rest = q[m.start(1):]
            if any(rest.startswith(k) for k in known if " " in k):
                continue
            if w in known or w in STOPWORDS or w.isdigit() or w in {v.lower() for vs in self.values.values() for v in vs}:
                continue
            if w in {"day", "week", "month", "quarter", "year", "date", "time", "order", "volume"}:
                continue
            unknown.append(w)
        return unknown

    # ------------------------------------------------------------------ planning
    def plan(self, question: str) -> Plan:
        q_raw = (question or "").strip()
        if not q_raw:
            return Plan(question=q_raw, refusal="Please ask a question about the sales data.")
        if len(q_raw) > MAX_QUESTION_CHARS:
            return Plan(question=q_raw[:MAX_QUESTION_CHARS],
                        refusal=f"Questions are limited to {MAX_QUESTION_CHARS} characters.")
        q = q_raw.lower()
        if any(re.search(p, q) for p in BLOCKED_PATTERNS):
            return Plan(question=q_raw, refusal=REFUSAL_UNSAFE)
        if any(re.search(p, q) for p in SCHEMA_PATTERNS):
            return Plan(question=q_raw, steps=[{"tool": "describe_schema"}])

        notes: list[str] = []
        q = self._fuzzy_fix(q, notes)
        q = q.replace("in-store", "in-store").replace("instore", "in-store")
        values = self._find_values(q)
        # "the Narnia region": a value-like word in front of a dimension word that matches no real value
        for m in re.finditer(r"\b(?:in|for|from|at)\s+(?:the\s+)?([a-z][a-z-]+)\s+(region|store|category|channel)\b", q):
            word, dim = m.group(1), m.group(2)
            if dim in self.dims and word not in STOPWORDS and dim not in values \
                    and word not in {v.lower() for v in self.values[dim]}:
                values[dim] = [word]
        masked = q
        for vs in values.values():
            for v in vs:  # "in-store" must not also count as the 'store' dimension
                masked = re.sub(r"(?<![a-z0-9])" + re.escape(v.lower()) + r"(?![a-z0-9])", " " * len(v), masked)
        metrics = self._find_metrics(masked)
        dims = self._find_dims(masked)
        periods = self._find_periods(q)
        unknown = self._unknown_dims(masked, metrics, dims)
        wants_chart = bool(re.search(CHART_WORDS, q))
        count_orders = bool(re.search(r"\b(how many orders|number of orders|order count|orders count|count of orders|"
                                      r"how many transactions|number of transactions|orders)\b", q))
        aov = bool(re.search(r"\b(average order value|aov|order value|basket size)\b", q))

        # ---- aggregation
        if re.search(r"\b(average|avg|mean|typical)\b", q):
            agg = "mean"
        elif re.search(r"\bmedian\b", q):
            agg = "median"
        elif re.search(r"\b(maximum|max)\b|\blargest single\b", q):
            agg = "max"
        elif re.search(r"\b(minimum|min)\b|\bsmallest single\b", q):
            agg = "min"
        elif re.search(r"\b(how many (distinct|different|unique)|number of (distinct|different|unique))\b", q):
            agg = "nunique"
        else:
            agg = "sum"

        # ---- correlation
        if re.search(r"\b(correlat\w*|relationship between|related to|relate to)\b", q):
            if len(metrics) < 2:
                return Plan(question=q_raw, refusal="To measure a correlation I need two numeric columns, e.g. "
                            "'correlation between discount and units'. Numeric columns: "
                            + ", ".join(self.metrics) + ".")
            steps = self._filters(values, periods if len(periods) == 1 else [], dims=[])
            method = "spearman" if re.search(r"\b(spearman|rank)\b", q) else "pearson"
            steps.append({"tool": "correlation", "columns": metrics[:2], "method": method})
            return Plan(question=q_raw, steps=steps, notes=notes)

        # ---- metric selection
        if aov:
            metric, agg = "revenue", "mean"
            notes.append("average order value = mean revenue per order row")
        elif metrics:
            metric = metrics[0]
        elif agg == "nunique" and dims:
            metric = dims[-1]
        elif count_orders or re.search(r"\bhow many\b", q):
            metric = self.id_column
            agg = "nunique" if agg == "nunique" else "count"
        elif re.search(r"\bbest[- ]selling\b", q):
            metric = "units"
            notes.append("'best-selling' measured by units sold")
        elif re.search(RANK_WORDS, q) and (dims or unknown):
            metric = "revenue"
            notes.append("no metric named; defaulted to revenue")
        elif unknown:
            metric = "revenue"
        else:
            return Plan(question=q_raw, refusal=REFUSAL_OUT_OF_SCOPE)
        if count_orders and not metrics and not aov and agg not in ("nunique",):
            metric, agg = self.id_column, "count"
        if agg in ("count",) and metric != self.id_column and not count_orders:
            agg = "sum"

        # ---- time-series / compare intent
        freq = None
        for f, words in TIME_WORDS.items():
            if any(self._has(q, w) >= 0 for w in words):
                freq = f
                break
        trend = bool(re.search(r"\b(trend|over time|time series|seasonality|seasonal)\b", q))
        compare = bool(re.search(r"\b(compare|compared|comparison|vs\.?|versus|against|year over year|yoy|"
                                 r"growth|grew|change from|changed from)\b", q))

        # Compare two periods
        if compare and (len(periods) >= 2 or re.search(r"\b(year over year|yoy)\b", q)):
            if len(periods) >= 2:
                pa, pb = sorted(periods[:2], key=lambda p: p.start)
            else:
                ly = self.max_date.year
                pa = Period(f"{ly - 1}-01-01", f"{ly - 1}-12-31", str(ly - 1))
                pb = Period(f"{ly}-01-01", f"{ly}-12-31", str(ly))
            by = dims[0] if dims else (unknown[0] if unknown else None)
            steps = self._filters(values, [], dims=[by] if by else [])
            steps.append({"tool": "compare_periods", "date_column": self.date_column, "metric": metric,
                          "agg": agg, "period_a": [pa.start, pa.end], "period_b": [pb.start, pb.end],
                          "label_a": pa.label, "label_b": pb.label, "by": by})
            if wants_chart and by:
                steps.append({"tool": "plot_bar", "title": f"{_title(metric, agg)} by {by}: {pa.label} vs {pb.label}"})
            return Plan(question=q_raw, steps=steps, notes=notes)

        is_rank = bool(re.search(RANK_WORDS, q)) or bool(re.search(r"\b(which|what)\s+\w*\s*(region|store|category|"
                                                                    r"product|channel|month|quarter|week|day|year)", q))
        n = self._top_n(q)
        ascending = bool(re.search(DESC_WORDS, q))

        # Time series (also "which month had the highest X")
        if (freq or trend) and not dims:
            freq = freq or "M"
            steps = self._filters(values, periods[:1], dims=[])
            steps.append({"tool": "time_series_resample", "date_column": self.date_column, "metric": metric,
                          "agg": agg, "freq": freq})
            if is_rank and (n or re.search(r"\b(which|what)\b", q)):
                steps.append({"tool": "top_n", "n": n or 1, "ascending": ascending})
            elif wants_chart or trend or freq:
                if wants_chart or trend:
                    steps.append({"tool": "plot_line", "title": _ts_title(metric, agg, freq, values, periods[:1])})
            return Plan(question=q_raw, steps=steps, notes=notes)

        # Group-by dimensions: named dims, else a dim with 2+ matched values ("online vs in-store")
        # a dimension pinned to a single value ("the North region") is a filter, not a grouping
        by = [d for d in dims if len(values.get(d, [])) != 1]
        for d, vs in values.items():
            if len(vs) >= 2 and d not in by:
                by.append(d)
        by += [u for u in unknown if u not in by]
        if agg == "nunique":
            by = [b for b in by if b != metric]
        if not by and is_rank and n:
            by = ["product"] if "product" in self.dims else []
            notes.append("ranking with no dimension named; ranked products")
        by = by[:2]
        steps = self._filters(values, periods[:1], dims=by)
        steps.append({"tool": "groupby_aggregate", "by": by, "metric": metric, "agg": agg})
        if by and is_rank:
            steps.append({"tool": "top_n", "n": n or (1 if re.search(r"\b(which|what)\b", q) else 5),
                          "ascending": ascending})
        if by and wants_chart:
            steps.append({"tool": "plot_bar", "title": _bar_title(metric, agg, by, values, periods[:1])})
        return Plan(question=q_raw, steps=steps, notes=notes)

    def _top_n(self, q: str) -> int | None:
        m = re.search(r"\b(?:top|bottom|best|worst|highest|lowest|first|leading)\s+(\d+|" + "|".join(NUM_WORDS) + r")\b", q)
        if not m:
            m = re.search(r"\b(\d+|" + "|".join(NUM_WORDS) + r")\s+(?:best|worst|top|highest|lowest|biggest|largest|smallest)\b", q)
        if not m:
            return None
        tok = m.group(1)
        return int(tok) if tok.isdigit() else NUM_WORDS[tok]

    def _filters(self, values: dict[str, list[str]], periods: list[Period], dims: list[str]) -> list[dict]:
        conds = []
        for d, vs in values.items():
            if d in dims and len(vs) < 2:
                # "revenue by region in the West" -> keep the filter; grouping still works
                pass
            if len(vs) == 1:
                conds.append({"column": d, "op": "==", "value": vs[0]})
            else:
                conds.append({"column": d, "op": "in", "value": vs})
        for p in periods:
            conds.append({"column": self.date_column, "op": "between", "value": [p.start, p.end]})
        return [{"tool": "filter", "conditions": conds}] if conds else []

    def repair(self, plan: Plan, error) -> Plan | None:
        """Agent-loop hook: fix a plan after an unknown-column error using the executor's suggestion."""
        if getattr(error, "kind", None) != "unknown_column" or not error.suggestions:
            return None
        bad, good = error.name, error.suggestions[0]
        if difflib.SequenceMatcher(None, bad.lower(), good.lower()).ratio() < 0.6:
            return None
        data = plan.model_dump()
        data["notes"] = list(data.get("notes", [])) + [f"replaced unknown column '{bad}' with '{good}'"]

        def fix(o):
            if isinstance(o, dict):
                return {k: fix(v) for k, v in o.items()}
            if isinstance(o, list):
                return [fix(v) for v in o]
            return good if o == bad else o
        data["steps"] = fix(data["steps"])
        return Plan.model_validate(data)


def _title(metric: str, agg: str) -> str:
    names = {"sum": "Total", "mean": "Average", "median": "Median", "count": "Count of", "nunique": "Distinct",
             "max": "Max", "min": "Min"}
    m = "orders" if metric == "order_id" else metric.replace("_", " ")
    return f"{names[agg]} {m}"


def _suffix(values, periods) -> str:
    parts = [", ".join(v) for v in values.values()] + [p.label for p in periods]
    return f" ({'; '.join(parts)})" if parts else ""


def _bar_title(metric, agg, by, values, periods) -> str:
    return f"{_title(metric, agg)} by {' & '.join(by)}{_suffix(values, periods)}"


def _ts_title(metric, agg, freq, values, periods) -> str:
    f = {"D": "daily", "W": "weekly", "M": "monthly", "Q": "quarterly", "Y": "yearly"}[freq]
    return f"{_title(metric, agg)}, {f}{_suffix(values, periods)}"
