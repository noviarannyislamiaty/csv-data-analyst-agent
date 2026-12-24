"""FastAPI service.  Run:  python3 -m uvicorn analyst_agent.api:app --port 8000  (uvicorn optional)."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import AnalystAgent
from .guardrails import MAX_QUESTION_CHARS


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


def create_app(agent: AnalystAgent | None = None) -> FastAPI:
    app = FastAPI(title="Brindlewood Data Analyst Agent", version="1.0.0")
    state = {"agent": agent}

    def get_agent() -> AnalystAgent:
        if state["agent"] is None:
            state["agent"] = AnalystAgent()
        return state["agent"]

    @app.get("/health")
    def health():
        a = get_agent()
        return {"status": "ok", "rows": len(a.df), "planner": getattr(a.planner, "name", "")}

    @app.get("/schema")
    def schema():
        return get_agent().ask("what columns are there").to_dict()

    @app.post("/ask")
    def ask(req: AskRequest):
        resp = get_agent().ask(req.question).to_dict()
        if resp.get("chart_path"):
            resp["chart_url"] = f"/charts/{Path(resp['chart_path']).name}"
        return resp

    @app.get("/charts/{name}")
    def chart(name: str):
        if "/" in name or "\\" in name or not name.endswith(".png"):
            raise HTTPException(400, "invalid chart name")
        path = get_agent().executor.output_dir / name
        if not path.is_file():
            raise HTTPException(404, "chart not found")
        return FileResponse(path, media_type="image/png")

    return app


app = create_app()
