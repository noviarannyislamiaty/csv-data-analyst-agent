import json
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from analyst_agent.api import create_app
from analyst_agent.cli import main
from conftest import ROOT


@pytest.fixture
def client(agent):
    return TestClient(create_app(agent))


def test_health(client):
    r = client.get("/health").json()
    assert r == {"status": "ok", "rows": 6000, "planner": "rule-based"}


def test_ask_returns_answer_and_chart_url(client):
    r = client.post("/ask", json={"question": "chart profit by category"}).json()
    assert r["status"] == "ok" and r["chart_url"].endswith(".png")
    img = client.get(r["chart_url"])
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"


def test_ask_validation_error(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_schema_endpoint(client):
    assert len(client.get("/schema").json()["table"]) == 14


def test_chart_path_traversal_blocked(client):
    assert client.get("/charts/..%2F..%2Fdata%2Fbrindlewood_sales.csv").status_code in (400, 404)
    assert client.get("/charts/missing.png").status_code == 404


def test_cli_ask_json(capsys):
    main(["ask", "total units in 2024", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok" and out["primary"] > 0


def test_cli_runs_as_module_from_other_cwd(tmp_path):
    p = subprocess.run([sys.executable, "-m", "analyst_agent.cli", "ask", "average discount by channel"],
                       cwd=tmp_path, env={"PYTHONPATH": str(ROOT), "PATH": ""}, capture_output=True, text=True,
                       timeout=120)
    assert p.returncode == 0 and p.stdout.startswith("[ok]")
