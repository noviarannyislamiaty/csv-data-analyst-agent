from pathlib import Path

from eval.golden import golden_cases, load_raw
from eval.run_eval import run_eval


def test_golden_set_size_and_coverage():
    cases = golden_cases(load_raw())
    assert len(cases) >= 30
    assert {c["kind"] for c in cases} == {"scalar", "label", "table", "comparison", "refused", "error"}


def test_expected_answers_are_independent_of_agent_code():
    src = (Path(__file__).resolve().parent.parent / "eval" / "golden.py").read_text()
    assert "analyst_agent" not in src.replace('"""', "").split("from __future__")[1]


def test_golden_accuracy(agent, tmp_path):
    rep = run_eval(agent, tmp_path / "r.json")
    failed = [c["question"] for c in rep["cases"] if not c["correct"]]
    assert rep["accuracy"] == 1.0, failed
    assert (tmp_path / "r.json").exists()
