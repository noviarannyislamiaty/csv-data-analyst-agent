"""The JSON plan schema shared by every planner (rule-based and LLM).

A plan is a short list of calls to a fixed, whitelisted tool set. There is no
free-form code anywhere in the schema, so a planner (including an LLM) can only
ask for operations the executor knows how to run safely.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Agg = Literal["sum", "mean", "median", "count", "nunique", "min", "max"]
MAX_STEPS = 8


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Condition(_Strict):
    column: str = Field(min_length=1, max_length=64)
    op: Literal["==", "!=", ">", ">=", "<", "<=", "in", "between"]
    value: Any

    @model_validator(mode="after")
    def _check_value(self) -> "Condition":
        if self.op == "in" and not (isinstance(self.value, list) and 1 <= len(self.value) <= 50):
            raise ValueError("'in' needs a list of 1-50 values")
        if self.op == "between" and not (isinstance(self.value, list) and len(self.value) == 2):
            raise ValueError("'between' needs [low, high]")
        return self


class DescribeSchema(_Strict):
    tool: Literal["describe_schema"] = "describe_schema"


class Filter(_Strict):
    tool: Literal["filter"] = "filter"
    conditions: list[Condition] = Field(min_length=1, max_length=10)


class GroupbyAggregate(_Strict):
    tool: Literal["groupby_aggregate"] = "groupby_aggregate"
    by: list[str] = Field(default_factory=list, max_length=3)
    metric: str
    agg: Agg = "sum"


class TopN(_Strict):
    tool: Literal["top_n"] = "top_n"
    n: int = Field(default=5, ge=1, le=50)
    ascending: bool = False


class TimeSeriesResample(_Strict):
    tool: Literal["time_series_resample"] = "time_series_resample"
    date_column: str = "order_date"
    metric: str
    agg: Agg = "sum"
    freq: Literal["D", "W", "M", "Q", "Y"] = "M"


class ComparePeriods(_Strict):
    tool: Literal["compare_periods"] = "compare_periods"
    date_column: str = "order_date"
    metric: str
    agg: Agg = "sum"
    period_a: tuple[str, str]
    period_b: tuple[str, str]
    label_a: str = "A"
    label_b: str = "B"
    by: str | None = None


class Correlation(_Strict):
    tool: Literal["correlation"] = "correlation"
    columns: list[str] = Field(min_length=2, max_length=6)
    method: Literal["pearson", "spearman"] = "pearson"


class PlotBar(_Strict):
    tool: Literal["plot_bar"] = "plot_bar"
    title: str = Field(default="", max_length=120)


class PlotLine(_Strict):
    tool: Literal["plot_line"] = "plot_line"
    title: str = Field(default="", max_length=120)


Step = Annotated[
    Union[DescribeSchema, Filter, GroupbyAggregate, TopN, TimeSeriesResample,
          ComparePeriods, Correlation, PlotBar, PlotLine],
    Field(discriminator="tool"),
]

TOOL_NAMES = ["describe_schema", "filter", "groupby_aggregate", "top_n", "time_series_resample",
              "compare_periods", "correlation", "plot_bar", "plot_line"]


class Plan(_Strict):
    """A validated plan. Either `refusal` is set (and steps is empty) or steps is non-empty."""

    question: str = ""
    steps: list[Step] = Field(default_factory=list, max_length=MAX_STEPS)
    refusal: str | None = None
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _steps_or_refusal(self) -> "Plan":
        if self.refusal is None and not self.steps:
            raise ValueError("a plan needs at least one step or a refusal")
        if self.refusal is not None and self.steps:
            raise ValueError("a refused plan must not contain steps")
        return self

    @field_validator("steps")
    @classmethod
    def _plot_last(cls, steps: list) -> list:
        for i, s in enumerate(steps):
            if s.tool in ("plot_bar", "plot_line") and i != len(steps) - 1:
                raise ValueError("plot steps must be the last step")
        return steps


def plan_json_schema() -> dict:
    """JSON schema handed to an LLM planner so it emits exactly this structure."""
    return Plan.model_json_schema()
