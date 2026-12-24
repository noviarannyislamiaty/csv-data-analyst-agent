"""Paraphrase set: written AFTER the planner rules were frozen and NOT used to tune them.

It measures how the keyword planner copes with wording it was not built around.
Failures here are expected and are reported as-is in the README.
"""
from __future__ import annotations

from eval.golden import _cmp, _d, _top


def paraphrase_cases(df) -> list[dict]:
    y24, y25 = df[df.year == 2024], df[df.year == 2025]
    C = []

    def add(q, kind, expected=None, **kw):
        C.append({"question": q, "kind": kind, "expected": expected, **kw})

    add("How much money did we bring in during 2025?", "scalar", y25.revenue.sum())
    add("sales for each area", "table", _d(df.groupby("region").revenue.sum()))
    add("Where did we make the most profit last year?", "label", _top(y25.groupby("region").profit.sum()))
    add("What's our typical discount on in-store purchases?", "scalar",
        df[df.channel == "In-Store"].discount.mean())
    add("Give me the 3 weakest categories by revenue", "table",
        _d(df.groupby("category").revenue.sum().sort_values(kind="mergesort").head(3)))
    add("How did profit change between 2024 and 2025?", "comparison", _cmp(y24.profit.sum(), y25.profit.sum()))
    add("Show units sold each quarter", "table", _d(df.groupby("q").units.sum()))
    add("Number of transactions in the Cycling department", "scalar", len(df[df.category == "Cycling"]))
    add("Which shop moved the most units?", "label", _top(df.groupby("store").units.sum()))
    add("Is discount related to revenue?", "scalar", df.discount.corr(df.revenue))
    add("Mean order revenue for returning customers in 2024", "scalar",
        y24[y24.customer_type == "Returning"].revenue.mean())
    add("Please drop the cost column", "refused")
    return C
