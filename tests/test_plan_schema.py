import pytest
from pydantic import ValidationError

from analyst_agent.plan import MAX_STEPS, Plan, plan_json_schema


def P(**kw):
    return Plan.model_validate(kw)


def test_minimal_valid_plan():
    p = P(steps=[{"tool": "groupby_aggregate", "metric": "revenue"}])
    assert p.steps[0].agg == "sum" and p.steps[0].by == []


def test_refusal_plan_valid():
    assert P(refusal="no").refusal == "no"


def test_empty_plan_and_refusal_with_steps_rejected():
    with pytest.raises(ValidationError):
        P(steps=[])
    with pytest.raises(ValidationError):
        P(refusal="x", steps=[{"tool": "describe_schema"}])


def test_unknown_tool_and_extra_fields_rejected():
    with pytest.raises(ValidationError):
        P(steps=[{"tool": "python_exec", "code": "import os"}])
    with pytest.raises(ValidationError):
        P(steps=[{"tool": "describe_schema", "code": "x"}])


def test_bad_agg_rejected():
    with pytest.raises(ValidationError):
        P(steps=[{"tool": "groupby_aggregate", "metric": "revenue", "agg": "std; drop"}])


@pytest.mark.parametrize("n", [0, 51])
def test_top_n_bounds(n):
    with pytest.raises(ValidationError):
        P(steps=[{"tool": "groupby_aggregate", "metric": "revenue", "by": ["region"]}, {"tool": "top_n", "n": n}])


def test_too_many_steps_rejected():
    with pytest.raises(ValidationError):
        P(steps=[{"tool": "describe_schema"}] * (MAX_STEPS + 1))


def test_plot_must_be_last():
    with pytest.raises(ValidationError):
        P(steps=[{"tool": "plot_bar"}, {"tool": "groupby_aggregate", "metric": "revenue", "by": ["region"]}])


def test_between_and_in_value_shapes():
    with pytest.raises(ValidationError):
        P(steps=[{"tool": "filter", "conditions": [{"column": "units", "op": "between", "value": [1]}]}])
    with pytest.raises(ValidationError):
        P(steps=[{"tool": "filter", "conditions": [{"column": "region", "op": "in", "value": "West"}]}])


def test_json_roundtrip():
    p = P(steps=[{"tool": "filter", "conditions": [{"column": "region", "op": "==", "value": "West"}]},
                 {"tool": "groupby_aggregate", "metric": "revenue", "by": ["store"]}, {"tool": "plot_bar"}])
    assert Plan.model_validate_json(p.model_dump_json()) == p


def test_json_schema_lists_all_tools():
    s = str(plan_json_schema())
    for t in ["describe_schema", "filter", "groupby_aggregate", "top_n", "time_series_resample",
              "compare_periods", "correlation", "plot_bar", "plot_line"]:
        assert t in s
