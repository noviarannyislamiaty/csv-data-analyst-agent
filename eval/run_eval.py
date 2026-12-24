"""Run the golden-question evaluation and write a JSON report.

  python3 -m eval.run_eval          (from the project root)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.golden import golden_cases, load_raw  # noqa: E402

REL_TOL = 1e-6


def _close(a, b) -> bool:
    if a is None or b is None:
        return False
    return math.isclose(float(a), float(b), rel_tol=REL_TOL, abs_tol=1e-6)


def check(case: dict, resp) -> bool:
    k = case["kind"]
    if k == "refused":
        return resp.status == "refused"
    if k == "error":
        return resp.status == "error" and resp.error_kind == case.get("error_kind")
    if resp.status != "ok":
        return False
    exp = case["expected"]
    if k == "scalar":
        return isinstance(resp.primary, (int, float)) and _close(resp.primary, exp)
    if k == "label":
        return resp.top_label == exp
    if k in ("table", "comparison"):
        got = resp.primary
        if not isinstance(got, dict) or set(map(str, got)) != set(exp):
            return False
        return all(_close(got[key], exp[key]) for key in exp)
    raise ValueError(k)


def run_eval(agent, report_path: Path | None = None) -> dict:
    cases = golden_cases(load_raw())
    rows = []
    for c in cases:
        r = agent.ask(c["question"])
        ok = check(c, r)
        rows.append({"question": c["question"], "kind": c["kind"], "correct": ok, "status": r.status,
                     "answer": r.answer})
    correct = sum(r["correct"] for r in rows)
    by_kind: dict[str, list[int]] = {}
    for r in rows:
        by_kind.setdefault(r["kind"], [0, 0])
        by_kind[r["kind"]][0] += r["correct"]
        by_kind[r["kind"]][1] += 1
    report = {"total": len(rows), "correct": correct, "accuracy": correct / len(rows),
              "by_kind": {k: {"correct": v[0], "total": v[1]} for k, v in by_kind.items()}, "cases": rows}
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    from analyst_agent import AnalystAgent
    rep = run_eval(AnalystAgent(), ROOT / "outputs" / "eval_report.json")
    for r in rep["cases"]:
        if not r["correct"]:
            print("FAIL:", r["question"], "->", r["status"], r["answer"][:160])
    print(f"golden accuracy: {rep['correct']}/{rep['total']} = {rep['accuracy']:.1%}")


def run_paraphrase(agent) -> dict:
    from eval.paraphrase import paraphrase_cases
    cases = paraphrase_cases(load_raw())
    rows = [{"question": c["question"], "correct": check(c, r := agent.ask(c["question"])), "answer": r.answer}
            for c in cases]
    return {"total": len(rows), "correct": sum(r["correct"] for r in rows), "cases": rows}
