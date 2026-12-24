"""OPTIONAL LLM planner adapter -- UNTESTED against a live API.

It asks a hosted LLM (Anthropic Messages API over HTTPS, via httpx) to return a plan
in exactly the same JSON schema the rule-based planner produces. Whatever comes back
is validated with pydantic before anything runs, so the LLM still cannot execute
code or call tools outside the whitelist.

Nothing in the test-suite or the demo calls the network. The only tested parts are
prompt construction and response parsing/validation (using canned responses through
an injected transport). Set ANTHROPIC_API_KEY (and optionally ANALYST_LLM_MODEL) to try it.
"""
from __future__ import annotations

import json
import os
import re

import httpx
import pandas as pd

from .plan import TOOL_NAMES, Plan, plan_json_schema

API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = os.environ.get("ANALYST_LLM_MODEL", "claude-opus-5-5")

SYSTEM_PROMPT = """You are the planning component of a read-only data-analysis agent.
Translate the user's question into a JSON plan that uses ONLY these tools: {tools}.
Never write code. Use only the columns listed. If the question is not about this data,
or asks to modify data, run code or send data anywhere, return {{"refusal": "<short reason>", "steps": []}}.
Return ONLY a JSON object matching this JSON schema:
{schema}
Columns (name: type, examples):
{columns}"""


def describe_columns(df: pd.DataFrame) -> str:
    lines = []
    for c in df.columns:
        s = df[c]
        ex = ", ".join(map(str, s.dropna().unique()[:5]))
        lines.append(f"- {c}: {s.dtype}, e.g. {ex}")
    return "\n".join(lines)


def build_messages(df: pd.DataFrame, question: str) -> dict:
    system = SYSTEM_PROMPT.format(tools=", ".join(TOOL_NAMES), schema=json.dumps(plan_json_schema()),
                                  columns=describe_columns(df))
    return {"system": system, "messages": [{"role": "user", "content": question}]}


def parse_plan(text: str, question: str) -> Plan:
    """Extract the first JSON object from the model text and validate it as a Plan."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("LLM response contained no JSON object")
    data = json.loads(m.group(0))
    data.setdefault("question", question)
    if data.get("refusal") and data.get("steps"):
        data["steps"] = []
    return Plan.model_validate(data)


class LLMPlanner:
    name = "llm (untested)"

    def __init__(self, df: pd.DataFrame, api_key: str | None = None, model: str = DEFAULT_MODEL,
                 transport: httpx.BaseTransport | None = None, timeout: float = 30.0):
        self.df = df
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.model = model
        self.client = httpx.Client(transport=transport, timeout=timeout)

    def _call(self, question: str, extra: str = "") -> str:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set; use the rule-based planner instead.")
        body = build_messages(self.df, question + extra)
        body.update({"model": self.model, "max_tokens": 1024})
        r = self.client.post(API_URL, json=body, headers={"x-api-key": self.api_key,
                                                          "anthropic-version": "2023-06-01",
                                                          "content-type": "application/json"})
        r.raise_for_status()
        return "".join(block.get("text", "") for block in r.json().get("content", []))

    def plan(self, question: str) -> Plan:
        return parse_plan(self._call(question), question)

    def repair(self, plan: Plan, error) -> Plan | None:
        """Send the guardrail error back once so the model can fix its plan."""
        try:
            text = self._call(plan.question, f"\n\nYour previous plan failed: {error.message} Return a corrected plan.")
            return parse_plan(text, plan.question)
        except Exception:
            return None
