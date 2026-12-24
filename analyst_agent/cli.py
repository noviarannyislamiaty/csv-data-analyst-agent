"""Command line interface.

  python3 -m analyst_agent.cli ask "Total revenue by region in 2025 as a chart"
  python3 -m analyst_agent.cli ask "..." --json
  python3 -m analyst_agent.cli repl
  python3 -m analyst_agent.cli demo        # runs the demo questions, writes outputs/
  python3 -m analyst_agent.cli eval        # runs the golden evaluation, writes outputs/eval_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import DEFAULT_CSV, PROJECT_ROOT, AnalystAgent

DEMO_QUESTIONS = [
    "What columns are in the data?",
    "What was total revenue in 2025?",
    "Chart total revenue by region in 2025",
    "Show the monthly revenue trend",
    "Top 5 products by profit",
    "Compare revenue 2024 vs 2025 by category as a chart",
    "What is the correlation between discount and units?",
    "Which store had the highest profit in Q3 2025?",
    "Average order value for Online vs In-Store",
    "Revenue by regoin",
    "Revenue by flavor",
    "Delete all rows where region is North",
    "What's the weather in Lisbon tomorrow?",
]


def _print(resp, as_json: bool) -> None:
    if as_json:
        print(json.dumps(resp.to_dict(), indent=2, default=str))
        return
    print(f"[{resp.status}] {resp.answer}")
    for row in resp.table[:10]:
        print("   ", row)
    if resp.chart_path:
        print(f"    chart: {resp.chart_path}")
    for n in resp.notes:
        print(f"    note: {n}")


def run_demo(agent: AnalystAgent, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [agent.ask(q).to_dict() for q in DEMO_QUESTIONS]
    for r in results:
        if r.get("chart_path"):
            r["chart_path"] = str(Path(r["chart_path"]).resolve().relative_to(PROJECT_ROOT))
    (out_dir / "demo_results.json").write_text(json.dumps(results, indent=2, default=str))
    lines = ["# Demo run (rule-based planner, offline)", ""]
    for r in results:
        lines.append(f"## Q: {r['question']}")
        lines.append(f"- status: `{r['status']}`  iterations: {r['iterations']}")
        lines.append(f"- answer: {r['answer']}")
        if r.get("chart_path"):
            lines.append(f"- chart: `{r['chart_path']}`")
        if r.get("notes"):
            lines.append(f"- notes: {'; '.join(r['notes'])}")
        lines.append("")
    (out_dir / "demo_results.md").write_text("\n".join(lines))
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="analyst_agent")
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--llm", action="store_true", help="use the UNTESTED LLM planner (needs ANTHROPIC_API_KEY)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--json", action="store_true")
    sub.add_parser("repl")
    sub.add_parser("demo")
    sub.add_parser("eval")
    args = ap.parse_args(argv)

    from .agent import load_csv
    df = load_csv(args.csv)
    planner = None
    if args.llm:
        from .llm_planner import LLMPlanner
        planner = LLMPlanner(df)
    agent = AnalystAgent(df=df, planner=planner)

    if args.cmd == "ask":
        _print(agent.ask(args.question), args.json)
    elif args.cmd == "repl":
        print("Ask about the sales data (empty line to quit).")
        for line in sys.stdin:
            if not line.strip():
                break
            _print(agent.ask(line.strip()), False)
    elif args.cmd == "demo":
        res = run_demo(agent, PROJECT_ROOT / "outputs")
        print(f"ran {len(res)} demo questions -> outputs/demo_results.md")
    elif args.cmd == "eval":
        sys.path.insert(0, str(PROJECT_ROOT))
        from eval.run_eval import run_eval, run_paraphrase
        para = run_paraphrase(agent)
        report = run_eval(agent, None)
        report["paraphrase"] = para
        out = PROJECT_ROOT / "outputs" / "eval_report.json"
        out.write_text(json.dumps(report, indent=2))
        print(f"golden accuracy: {report['correct']}/{report['total']} = {report['accuracy']:.1%}")
        print(f"paraphrase (unseen wording) accuracy: {para['correct']}/{para['total']} = "
              f"{para['correct'] / para['total']:.1%}")
        for k, v in report["by_kind"].items():
            print(f"  {k:<11} {v['correct']}/{v['total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
