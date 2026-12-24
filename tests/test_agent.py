import json
import math
from pathlib import Path

from analyst_agent.agent import AnalystAgent
from analyst_agent.narrator import fmt_value
from analyst_agent.plan import Plan


class FixedPlanner:
    """Stands in for an LLM planner: returns a canned plan with a misspelled column."""
    name = "fixed"

    def __init__(self, plan):
        self._plan = plan

    def plan(self, q):
        return self._plan


def test_answer_cites_correct_number(agent, raw):
    r = agent.ask("What was total revenue in 2025?")
    exp = raw[raw.order_date.dt.year == 2025].revenue.sum()
    assert r.status == "ok" and math.isclose(r.primary, exp)
    assert fmt_value(exp, "revenue", "sum") in r.answer


def test_chart_saved_and_response_json_serialisable(agent):
    r = agent.ask("Chart total revenue by region in 2025")
    assert r.chart_path and Path(r.chart_path).stat().st_size > 5_000
    json.dumps(r.to_dict())


def test_repair_loop_fixes_misspelled_column(df, tmp_path):
    from analyst_agent.planner import RuleBasedPlanner
    bad = Plan.model_validate({"steps": [{"tool": "groupby_aggregate", "metric": "revenue", "by": ["regoin"]}]})
    planner = RuleBasedPlanner(df)
    planner.plan = lambda q: bad
    r = AnalystAgent(df=df, planner=planner, chart_dir=tmp_path).ask("anything")
    assert r.status == "ok" and r.iterations == 2
    assert any("replaced unknown column 'regoin'" in n for n in r.notes)


def test_planner_without_repair_returns_error(df, tmp_path):
    bad = Plan.model_validate({"steps": [{"tool": "groupby_aggregate", "metric": "revnue"}]})
    r = AnalystAgent(df=df, planner=FixedPlanner(bad), chart_dir=tmp_path).ask("x")
    assert r.status == "error" and r.suggestions[0] == "revenue"


def test_invalid_dict_plan_from_planner_is_caught(df, tmp_path):
    r = AnalystAgent(df=df, planner=FixedPlanner({"steps": [{"tool": "exec", "code": "1"}]}),
                     chart_dir=tmp_path).ask("x")
    assert r.status == "error" and r.error_kind == "invalid_plan"


def test_nan_cleaned_in_to_dict(agent):
    d = agent.ask("Compare revenue 2024 vs 2025").to_dict()
    assert d["status"] == "ok" and set(d["primary"]) == {"a", "b", "change", "pct_change"}


def test_narrative_for_ranking_mentions_share(agent):
    r = agent.ask("Top 3 regions by revenue")
    assert "% of the total" in r.answer and "Showing 3 of 5 groups" in r.answer


def test_narrative_correlation_caveat(agent):
    assert "does not prove" in agent.ask("correlation between discount and units").answer


def test_fmt_value():
    assert fmt_value(1234.5, "revenue", "sum") == "$1,234.50"
    assert fmt_value(0.0944, "discount", "mean") == "9.44%"
    assert fmt_value(12.0, "order_id", "count") == "12"
