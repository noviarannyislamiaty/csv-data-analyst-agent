import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analyst_agent.agent import AnalystAgent, load_csv  # noqa: E402
from analyst_agent.executor import Executor  # noqa: E402
from analyst_agent.planner import RuleBasedPlanner  # noqa: E402

CSV = ROOT / "data" / "brindlewood_sales.csv"


@pytest.fixture(scope="session")
def df():
    return load_csv(CSV)


@pytest.fixture(scope="session")
def raw():
    d = pd.read_csv(CSV)
    d["order_date"] = pd.to_datetime(d["order_date"])
    return d


@pytest.fixture
def agent(df, tmp_path):
    return AnalystAgent(df=df, chart_dir=tmp_path / "charts")


@pytest.fixture
def executor(df, tmp_path):
    return Executor(df, output_dir=tmp_path / "charts")


@pytest.fixture(scope="session")
def planner(df):
    return RuleBasedPlanner(df)
