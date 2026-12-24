import pytest

from analyst_agent.plan import Plan


def tools(plan: Plan) -> list[str]:
    return [s.tool for s in plan.steps]


def step(plan: Plan, tool: str):
    return next(s for s in plan.steps if s.tool == tool)


def test_plans_are_always_valid_plan_objects(planner):
    for q in ["total revenue", "hello", "", "chart profit by store", "x" * 1000]:
        assert isinstance(planner.plan(q), Plan)


def test_schema_question(planner):
    assert tools(planner.plan("What columns are in the data?")) == ["describe_schema"]


def test_simple_total(planner):
    p = planner.plan("total revenue")
    s = step(p, "groupby_aggregate")
    assert (s.metric, s.agg, s.by) == ("revenue", "sum", [])


@pytest.mark.parametrize("word,metric", [("sales", "revenue"), ("unit price", "unit_price")])
def test_metric_synonyms(planner, word, metric):
    assert step(planner.plan(f"total {word} by region"), "groupby_aggregate").metric == metric


@pytest.mark.parametrize("word,agg", [("average", "mean"), ("maximum", "max")])
def test_aggregation_words(planner, word, agg):
    assert step(planner.plan(f"{word} revenue"), "groupby_aggregate").agg == agg


@pytest.mark.parametrize("word,dim", [("segment", "customer_type")])
def test_dimension_synonyms(planner, word, dim):
    assert step(planner.plan(f"revenue by {word}"), "groupby_aggregate").by == [dim]


def test_fuzzy_column_typo(planner):
    p = planner.plan("profit by regoin")
    assert step(p, "groupby_aggregate").by == ["region"]
    assert any("regoin" in n for n in p.notes)


def test_value_filter_detected(planner):
    p = planner.plan("revenue for Camping in the West")
    conds = {c.column: c.value for c in step(p, "filter").conditions}
    assert conds == {"category": "Camping", "region": "West"}


def test_two_values_become_grouping(planner):
    p = planner.plan("Average order value for Online vs In-Store")
    g = step(p, "groupby_aggregate")
    assert g.by == ["channel"] and g.metric == "revenue" and g.agg == "mean"


def test_year_filter(planner):
    c = step(planner.plan("profit in 2024"), "filter").conditions[0]
    assert (c.column, c.op, c.value) == ("order_date", "between", ["2024-01-01", "2024-12-31"])


def test_quarter_filter(planner):
    c = step(planner.plan("revenue in Q2 2025"), "filter").conditions[0]
    assert c.value == ["2025-04-01", "2025-06-30"]


def test_month_filter(planner):
    c = step(planner.plan("units in February 2024"), "filter").conditions[0]
    assert c.value == ["2024-02-01", "2024-02-29"]


def test_top_n(planner):
    p = planner.plan("top 7 products by revenue")
    assert tools(p) == ["groupby_aggregate", "top_n"] and step(p, "top_n").n == 7


def test_top_n_word_number_and_bottom(planner):
    assert step(planner.plan("top three stores by profit"), "top_n").n == 3
    assert step(planner.plan("bottom 2 regions by units"), "top_n").ascending is True


def test_which_gives_top_1(planner):
    p = planner.plan("Which region had the highest revenue?")
    assert step(p, "top_n").n == 1 and step(p, "top_n").ascending is False


def test_trend_makes_line_chart(planner):
    p = planner.plan("show the monthly revenue trend")
    assert tools(p) == ["time_series_resample", "plot_line"]


@pytest.mark.parametrize("word,freq", [("weekly", "W"), ("quarterly", "Q")])
def test_frequency_words(planner, word, freq):
    assert step(planner.plan(f"{word} profit"), "time_series_resample").freq == freq


def test_chart_word_adds_bar(planner):
    assert tools(planner.plan("chart revenue by category"))[-1] == "plot_bar"


def test_compare_two_years(planner):
    s = step(planner.plan("compare profit 2025 vs 2024"), "compare_periods")
    assert s.period_a == ("2024-01-01", "2024-12-31") and s.label_b == "2025"


def test_year_over_year_uses_last_two_years(planner):
    s = step(planner.plan("year over year revenue growth"), "compare_periods")
    assert (s.label_a, s.label_b) == ("2024", "2025")


def test_compare_by_dimension(planner):
    s = step(planner.plan("compare revenue 2024 vs 2025 by region"), "compare_periods")
    assert s.by == "region"


def test_correlation_plan(planner):
    s = step(planner.plan("correlation between discount and units"), "correlation")
    assert s.columns == ["discount", "units"] and s.method == "pearson"


def test_correlation_needs_two_metrics(planner):
    assert planner.plan("correlation of discount").refusal


def test_count_orders(planner):
    s = step(planner.plan("how many orders in 2025"), "groupby_aggregate")
    assert (s.metric, s.agg) == ("order_id", "count")


def test_distinct_count(planner):
    s = step(planner.plan("how many distinct products are there"), "groupby_aggregate")
    assert (s.metric, s.agg, s.by) == ("product", "nunique", [])


def test_unknown_dimension_kept_for_executor(planner):
    assert "flavor" in step(planner.plan("revenue by flavor"), "groupby_aggregate").by


def test_single_value_dimension_is_filter_not_group(planner):
    p = planner.plan("revenue by category for the North region")
    assert step(p, "groupby_aggregate").by == ["category"]
