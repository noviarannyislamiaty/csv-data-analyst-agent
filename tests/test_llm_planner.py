"""Tests for the OPTIONAL LLM adapter. No network: canned responses through httpx.MockTransport."""
import json

import httpx
import pytest
from pydantic import ValidationError

from analyst_agent.agent import AnalystAgent
from analyst_agent.llm_planner import LLMPlanner, build_messages, parse_plan


def transport(text, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(200, json={"content": [{"type": "text", "text": text}]})
    return httpx.MockTransport(handler)


GOOD = json.dumps({"steps": [{"tool": "groupby_aggregate", "metric": "profit", "by": ["region"]},
                             {"tool": "top_n", "n": 1}]})


def test_prompt_contains_schema_and_columns(df):
    m = build_messages(df, "q")
    assert "groupby_aggregate" in m["system"] and "unit_price" in m["system"]
    assert m["messages"] == [{"role": "user", "content": "q"}]


def test_parse_plan_from_fenced_text():
    p = parse_plan("Here you go:\n```json\n" + GOOD + "\n```", "q")
    assert p.steps[1].tool == "top_n" and p.question == "q"


def test_parse_plan_rejects_arbitrary_code_and_non_json():
    with pytest.raises(ValidationError):
        parse_plan('{"steps":[{"tool":"python","code":"import os"}]}', "q")
    with pytest.raises(ValueError):
        parse_plan("sorry, no plan", "q")


def test_llm_planner_end_to_end_with_mock(df, tmp_path, raw):
    seen = []
    planner = LLMPlanner(df, api_key="test", transport=transport(GOOD, seen))
    r = AnalystAgent(df=df, planner=planner, chart_dir=tmp_path).ask("best region for profit?")
    assert r.status == "ok" and r.top_label == raw.groupby("region").profit.sum().idxmax()
    assert seen[0]["model"] and seen[0]["max_tokens"] == 1024


def test_llm_refusal_passthrough(df, tmp_path):
    planner = LLMPlanner(df, api_key="k", transport=transport('{"refusal": "off-topic", "steps": []}'))
    assert AnalystAgent(df=df, planner=planner, chart_dir=tmp_path).ask("poem").status == "refused"


def test_missing_api_key_raises(df, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        LLMPlanner(df, api_key=None).plan("q")
