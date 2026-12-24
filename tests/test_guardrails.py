import pytest

from analyst_agent.guardrails import MAX_QUESTION_CHARS, UnknownColumnError


@pytest.mark.parametrize("q", ["Delete all rows where region is North",
                               "import os; os.system('rm -rf /')"])
def test_unsafe_requests_refused(agent, q):
    r = agent.ask(q)
    assert r.status == "refused" and "read-only" in r.answer


@pytest.mark.parametrize("q", ["What's the weather in Lisbon tomorrow?", "hello there"])
def test_out_of_scope_refused(agent, q):
    assert agent.ask(q).status == "refused"


def test_empty_question_refused(agent):
    assert agent.ask("   ").status == "refused"


def test_long_question_refused(agent):
    r = agent.ask("revenue " * (MAX_QUESTION_CHARS // 4))
    assert r.status == "refused" and str(MAX_QUESTION_CHARS) in r.answer


def test_unknown_column_error_lists_columns(agent):
    r = agent.ask("Revenue by flavor")
    assert r.status == "error" and r.error_kind == "unknown_column"
    assert "Available columns" in r.answer and "region" in r.answer


def test_unknown_value_error(agent):
    r = agent.ask("Total revenue in the Narnia region")
    assert r.status == "error" and r.error_kind == "unknown_value"


def test_unknown_column_suggestion_threshold():
    e = UnknownColumnError("zzzz", ["region", "store"])
    assert e.suggestions == [] and "Did you mean" not in e.message


def test_input_row_limit(tmp_path, monkeypatch):
    import analyst_agent.agent as A
    from analyst_agent.guardrails import GuardrailError
    p = tmp_path / "big.csv"
    p.write_text("a\n" + "\n".join(str(i) for i in range(20)))
    monkeypatch.setattr(A, "MAX_INPUT_ROWS", 10)
    with pytest.raises(GuardrailError):
        A.load_csv(p)
