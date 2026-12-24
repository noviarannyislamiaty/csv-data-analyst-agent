import math

import pytest

from analyst_agent.guardrails import GuardrailError, UnknownColumnError, UnknownValueError
from analyst_agent.plan import Plan


def run(ex, *steps):
    return ex.run(Plan.model_validate({"steps": list(steps)}))


def test_scalar_sum(executor, raw):
    r = run(executor, {"tool": "groupby_aggregate", "metric": "revenue"})
    assert r.kind == "scalar" and math.isclose(r.value, raw.revenue.sum())


def test_groupby_sorted_desc(executor, raw):
    r = run(executor, {"tool": "groupby_aggregate", "metric": "profit", "by": ["region"]})
    exp = raw.groupby("region").profit.sum().sort_values(ascending=False)
    assert list(r.table.region) == list(exp.index)
    assert r.table.sum_profit.tolist() == pytest.approx(exp.tolist())


def test_groupby_two_columns(executor, raw):
    r = run(executor, {"tool": "groupby_aggregate", "metric": "units", "by": ["region", "channel"]})
    assert len(r.table) == 10
    assert r.table.sum_units.sum() == raw.units.sum()


@pytest.mark.parametrize("agg", ["median"])
def test_aggs(executor, raw, agg):
    r = run(executor, {"tool": "groupby_aggregate", "metric": "unit_price", "agg": agg})
    assert math.isclose(r.value, getattr(raw.unit_price, agg)())


def test_count_rows(executor, raw):
    r = run(executor, {"tool": "groupby_aggregate", "metric": "order_id", "agg": "count", "by": ["category"]})
    assert r.primary() == {k: float(v) for k, v in raw.groupby("category").size().items()}


def test_filter_equality_case_insensitive(executor, raw):
    r = run(executor, {"tool": "filter", "conditions": [{"column": "region", "op": "==", "value": "west"}]},
            {"tool": "groupby_aggregate", "metric": "revenue"})
    assert math.isclose(r.value, raw[raw.region == "West"].revenue.sum())
    assert r.rows_considered == (raw.region == "West").sum()


def test_filter_numeric_and_in(executor, raw):
    r = run(executor, {"tool": "filter", "conditions": [
        {"column": "units", "op": ">=", "value": 5}, {"column": "channel", "op": "in", "value": ["Online"]}]},
        {"tool": "groupby_aggregate", "metric": "order_id", "agg": "count"})
    assert r.value == ((raw.units >= 5) & (raw.channel == "Online")).sum()


def test_filter_date_between_inclusive(executor, raw):
    r = run(executor, {"tool": "filter", "conditions": [
        {"column": "order_date", "op": "between", "value": ["2025-12-01", "2025-12-31"]}]},
        {"tool": "groupby_aggregate", "metric": "order_id", "agg": "count"})
    assert r.value == ((raw.order_date >= "2025-12-01") & (raw.order_date <= "2025-12-31")).sum()


def test_top_n_ascending(executor, raw):
    r = run(executor, {"tool": "groupby_aggregate", "metric": "revenue", "by": ["store"]},
            {"tool": "top_n", "n": 2, "ascending": True})
    exp = raw.groupby("store").revenue.sum().sort_values().head(2)
    assert list(r.table.store) == list(exp.index)
    assert r.extra["total_groups"] == 10


def test_resample_monthly(executor, raw):
    r = run(executor, {"tool": "time_series_resample", "metric": "revenue", "freq": "M"})
    assert len(r.table) == 24 and r.table.period.iloc[0] == "2024-01"
    assert r.table.sum_revenue.sum() == pytest.approx(raw.revenue.sum())


def test_resample_weekly_total(executor, raw):
    from analyst_agent.plan import TimeSeriesResample
    r = executor._resample(executor.df, TimeSeriesResample(metric="units", freq="W"))  # untruncated
    assert r.table.sum_units.sum() == raw.units.sum()
    assert len(r.table) > 100


def test_compare_periods_scalar(executor, raw):
    r = run(executor, {"tool": "compare_periods", "metric": "revenue", "period_a": ["2024-01-01", "2024-12-31"],
                       "period_b": ["2025-01-01", "2025-12-31"]})
    a = raw[raw.order_date.dt.year == 2024].revenue.sum()
    b = raw[raw.order_date.dt.year == 2025].revenue.sum()
    s = r.primary()
    assert s["a"] == pytest.approx(a) and s["b"] == pytest.approx(b)
    assert s["pct_change"] == pytest.approx((b - a) / a * 100)


def test_compare_periods_by_group(executor):
    r = run(executor, {"tool": "compare_periods", "metric": "units", "by": "region", "label_a": "y24",
                       "label_b": "y25", "period_a": ["2024-01-01", "2024-12-31"],
                       "period_b": ["2025-01-01", "2025-12-31"]})
    assert set(r.table.columns) >= {"region", "y24", "y25", "change", "pct_change"}
    assert r.table["pct_change"].is_monotonic_decreasing


def test_correlation(executor, raw):
    r = run(executor, {"tool": "correlation", "columns": ["discount", "units"]})
    assert r.value == pytest.approx(raw.discount.corr(raw.units))


def test_describe_schema(executor):
    r = run(executor, {"tool": "describe_schema"})
    assert r.kind == "schema" and len(r.table) == 14
    assert dict(zip(r.table.column, r.table.type))["order_date"] == "date"


def test_plot_bar_creates_png(executor):
    r = run(executor, {"tool": "groupby_aggregate", "metric": "revenue", "by": ["region"]},
            {"tool": "plot_bar", "title": "Revenue by region"})
    with open(r.chart_path, "rb") as f:
        assert f.read(8) == b"\x89PNG\r\n\x1a\n"


def test_plot_line_creates_png(executor):
    r = run(executor, {"tool": "time_series_resample", "metric": "profit"}, {"tool": "plot_line", "title": "t"})
    assert r.chart_path.endswith(".png")


def test_unknown_column(executor):
    with pytest.raises(UnknownColumnError) as e:
        run(executor, {"tool": "groupby_aggregate", "metric": "revenue", "by": ["regon"]})
    assert e.value.suggestions[0] == "region"


def test_unknown_value(executor):
    with pytest.raises(UnknownValueError) as e:
        run(executor, {"tool": "filter", "conditions": [{"column": "category", "op": "==", "value": "Campng"}]},
            {"tool": "groupby_aggregate", "metric": "revenue"})
    assert "Camping" in e.value.suggestions


def test_non_numeric_metric_rejected(executor):
    with pytest.raises(GuardrailError) as e:
        run(executor, {"tool": "groupby_aggregate", "metric": "region", "agg": "sum"})
    assert e.value.kind == "bad_metric"


def test_empty_filter_result(executor):
    with pytest.raises(GuardrailError) as e:
        run(executor, {"tool": "filter", "conditions": [{"column": "units", "op": ">", "value": 10_000}]},
            {"tool": "groupby_aggregate", "metric": "revenue"})
    assert e.value.kind == "empty_result"


def test_too_many_groups(executor):
    with pytest.raises(GuardrailError) as e:
        run(executor, {"tool": "groupby_aggregate", "metric": "units", "by": ["order_id"]})
    assert e.value.kind == "too_many_groups"


def test_top_n_without_table(executor):
    with pytest.raises(GuardrailError):
        run(executor, {"tool": "top_n", "n": 3})


def test_plot_without_table(executor):
    with pytest.raises(GuardrailError):
        run(executor, {"tool": "groupby_aggregate", "metric": "revenue"}, {"tool": "plot_bar"})


def test_filter_only_plan_rejected(executor):
    with pytest.raises(GuardrailError):
        run(executor, {"tool": "filter", "conditions": [{"column": "units", "op": ">", "value": 1}]})


def test_result_row_limit(executor):
    r = run(executor, {"tool": "time_series_resample", "metric": "units", "freq": "D"})
    assert len(r.table) == 50
    assert any("truncated" in n for n in r.notes)


def test_executor_does_not_mutate_input(executor, df):
    before = df.copy()
    run(executor, {"tool": "filter", "conditions": [{"column": "region", "op": "==", "value": "North"}]},
        {"tool": "groupby_aggregate", "metric": "revenue", "by": ["store"]})
    assert df.equals(before)
