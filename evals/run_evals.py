"""End-to-end evaluation of the agent pipeline against cases with known answers.

The synthetic data has planted ground truth (see insightpilot/data/generate.py),
so each case checks that the final report reaches the right conclusion.

    python evals/run_evals.py              # all cases
    python evals/run_evals.py --case seasonality

Note: this calls the real model. On a free tier it uses part of your daily
quota (~10-25 requests per case); on a paid provider it costs money.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from insightpilot.orchestrator import Orchestrator
from insightpilot.providers import resolved_model

HERE = Path(__file__).parent


def grade(case: dict, report, orch: Orchestrator) -> dict:
    text = (report.report_markdown + " " + " ".join(
        f"{f.headline} {f.evidence}" for f in report.findings)).lower()
    checks: dict[str, bool] = {"status": report.status == case["expect_status"]}
    for group in case.get("must_mention", []):
        checks[f"mentions:{'|'.join(group)}"] = any(word in text for word in group)
    if sql := case.get("truth_sql"):
        truth = str(orch.db.query(sql).rows[0][0])
        checks[f"truth:{truth}"] = truth.lower() in text
    errors = sum(1 for q in report.queries if q.error)
    return {
        "id": case["id"],
        "passed": all(checks.values()),
        "checks": checks,
        "approved": report.review.approved if report.review else None,
        "queries": len(report.queries),
        "query_errors": errors,
        "duration_s": report.duration_s,
        "cost_usd": report.usage.estimated_cost_usd if report.usage else None,
        "run_id": report.run_id,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", action="append", help="Run only these case ids")
    args = parser.parse_args()

    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    if args.case:
        cases = [c for c in cases if c["id"] in args.case]

    orch = Orchestrator()
    results = []
    for case in cases:
        print(f"> {case['id']}: {case['question']}", flush=True)
        try:
            result = grade(case, orch.run(case["question"]), orch)
        except Exception as exc:  # an eval run must record failures, not crash
            result = {"id": case["id"], "passed": False, "error": repr(exc)}
        results.append(result)
        print(f"  {'PASS' if result['passed'] else 'FAIL'} {result.get('checks', '')}")

    done = [r for r in results if "error" not in r]
    total_queries = sum(r["queries"] for r in done) or 1
    costs = [r["cost_usd"] for r in done if r["cost_usd"] is not None]
    summary = {
        "pass_rate": round(sum(r["passed"] for r in results) / max(len(results), 1), 3),
        "critic_approval_rate": round(
            sum(bool(r["approved"]) for r in done) / max(len(done), 1), 3),
        "sql_error_rate": round(sum(r["query_errors"] for r in done) / total_queries, 3),
        "avg_duration_s": round(sum(r["duration_s"] for r in done) / max(len(done), 1), 1),
        "avg_cost_usd": round(sum(costs) / len(costs), 4) if costs else None,
        "provider": orch.settings.provider,
        "model": resolved_model(orch.settings),
    }

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2),
                   encoding="utf-8")

    print("\n| Case | Result | Queries | SQL errors | Time (s) | Cost ($) |")
    print("|---|---|---|---|---|---|")
    for r in results:
        if "error" in r:
            print(f"| {r['id']} | ERROR | - | - | - | - |")
        else:
            print(f"| {r['id']} | {'✅' if r['passed'] else '❌'} | {r['queries']} | "
                  f"{r['query_errors']} | {r['duration_s']} | {r['cost_usd']} |")
    print(f"\nSummary: {json.dumps(summary)}\nSaved to {out}")
    return 0 if summary["pass_rate"] == 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
