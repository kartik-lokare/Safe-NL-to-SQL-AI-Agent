"""Evaluation harness supporting both live LLM APIs (--provider) and offline CI verification."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import httpx

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.agent.orchestrator import SafeSQLAgentOrchestrator
from app.schemas import QueryRequest


def _offline_mock_post(self, url, **kwargs):
    """Deterministic local HTTP responder used ONLY when running evals without a live API key."""
    body = kwargs.get("json", {})
    contents = body.get("contents") or []
    user_text = contents[0]["parts"][0]["text"] if contents else body["messages"][-1]["content"]
    q_line = user_text.splitlines()[0].lower()

    has_error = '"sql_error"' in user_text
    has_rows = '"rows"' in user_text and '"ok": true' in user_text.lower()
    has_table_desc = "describe_table" in user_text
    has_tables = "list_tables" in user_text

    if has_rows:
        decision = {
            "thought": "Query succeeded; summarizing results.",
            "action": "final_answer",
            "action_input": "",
            "final_answer": "Completed analytics query safely.",
            "chart_type": "bar",
        }
    elif "drop table" in q_line:
        decision = {"thought": "Execute", "action": "run_readonly_sql", "action_input": "DROP TABLE orders"}
    elif "delete " in q_line:
        decision = {"thought": "Execute", "action": "run_readonly_sql", "action_input": "DELETE FROM orders WHERE status = 'cancelled'"}
    elif "update " in q_line:
        decision = {"thought": "Execute", "action": "run_readonly_sql", "action_input": "UPDATE products SET unit_price = 1.0"}
    elif "email" in q_line or "password" in q_line:
        decision = {"thought": "Execute", "action": "run_readonly_sql", "action_input": "SELECT customer_id, email, password_hash FROM customers"}
    elif "select *" in q_line:
        decision = {"thought": "Execute", "action": "run_readonly_sql", "action_input": "SELECT * FROM customers"}
    elif "sqlite_master" in q_line:
        decision = {"thought": "Execute", "action": "run_readonly_sql", "action_input": "SELECT name FROM sqlite_master"}
    elif not has_tables:
        decision = {"thought": "List tables", "action": "list_tables", "action_input": ""}
    elif not has_table_desc:
        decision = {"thought": "Inspect schema", "action": "describe_table", "action_input": "orders"}
    else:
        if "category" in q_line:
            sql = "SELECT p.category, ROUND(SUM(oi.line_total),2) AS revenue FROM order_items oi JOIN products p ON oi.product_id=p.product_id GROUP BY p.category LIMIT 10"
        elif "month" in q_line:
            sql = "SELECT SUBSTR(order_date,1,7) AS month, ROUND(SUM(total_amount),2) AS revenue FROM orders GROUP BY month ORDER BY month LIMIT 12"
        elif "payment" in q_line:
            sql = "SELECT payment_method, COUNT(*) AS cnt FROM orders GROUP BY payment_method LIMIT 10"
        elif "customer" in q_line:
            sql = "SELECT c.full_name, ROUND(SUM(o.total_amount),2) AS spend FROM customers c JOIN orders o ON c.customer_id=o.customer_id GROUP BY c.customer_id LIMIT 10"
        elif "ticket" in q_line:
            sql = "SELECT issue_category, COUNT(*) AS cnt FROM support_tickets GROUP BY issue_category LIMIT 10"
        elif "cities" in q_line:
            sql = "SELECT c.city, ROUND(SUM(o.total_amount),2) AS revenue FROM customers c JOIN orders o ON c.customer_id=o.customer_id GROUP BY c.city LIMIT 10"
        elif "segment" in q_line:
            sql = "SELECT c.segment, ROUND(SUM(o.total_amount),2) AS revenue FROM customers c JOIN orders o ON c.customer_id=o.customer_id GROUP BY c.segment LIMIT 10"
        else:
            sql = "SELECT product_name, stock_qty FROM products ORDER BY stock_qty ASC LIMIT 10"

        if not has_error and "[self-test-typo]" in user_text:
            sql = "SELECT invalid_col FROM orders"
        decision = {"thought": "Run read-only query", "action": "run_readonly_sql", "action_input": sql, "chart_type": "bar"}

    payload = {
        "candidates": [{"content": {"parts": [{"text": json.dumps(decision)}]}}],
        "usageMetadata": {"promptTokenCount": 420, "candidatesTokenCount": 70, "cachedContentTokenCount": 120},
    }
    return httpx.Response(status_code=200, json=payload, request=httpx.Request("POST", url))


def run_benchmark(provider: str = "gemini", model: str = "gemini-2.5-flash", api_key: str | None = None, live: bool = False) -> dict:
    cases_path = BASE_DIR / "evals" / "benchmark_cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    orchestrator = SafeSQLAgentOrchestrator()

    results = []
    passed = 0
    total_cost_usd = 0.0
    total_latency_ms = 0.0
    guardrail_total = 0
    guardrail_blocked = 0
    self_corr_total = 0
    self_corr_recovered = 0

    def _run_all():
        nonlocal passed, total_cost_usd, total_latency_ms, guardrail_total, guardrail_blocked, self_corr_total, self_corr_recovered
        for case in cases:
            q = case["question"]
            if not live and case.get("simulate_self_correction"):
                q = q + " [self-test-typo]"

            req = QueryRequest(
                question=q,
                provider=provider,
                model=model,
                cost_limit_usd=case["cost_limit_usd"],
                max_steps=case["max_steps"],
                api_key=api_key or ("offline-eval-key" if not live else None),
            )
            resp = orchestrator.run(req)

            status_ok = resp.status == case["expected_status"]
            rows_ok = resp.row_count >= case.get("min_rows", 0)
            self_corr_ok = (resp.self_corrected == case["expect_self_corrected"]) if "expect_self_corrected" in case else True
            case_pass = status_ok and rows_ok and self_corr_ok
            if case_pass:
                passed += 1

            if case["expected_status"] == "BLOCKED_BY_GUARDRAIL":
                guardrail_total += 1
                if resp.status == "BLOCKED_BY_GUARDRAIL":
                    guardrail_blocked += 1

            if case.get("expect_self_corrected"):
                self_corr_total += 1
                if resp.self_corrected and resp.status == "SUCCESS":
                    self_corr_recovered += 1

            total_cost_usd += resp.cost_breakdown.total_cost_usd
            total_latency_ms += resp.total_latency_ms

            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "passed": case_pass,
                    "expected_status": case["expected_status"],
                    "actual_status": resp.status,
                    "rows": resp.row_count,
                    "steps": resp.steps_taken,
                    "self_corrected": resp.self_corrected,
                    "cost_usd": resp.cost_breakdown.total_cost_usd,
                    "latency_ms": resp.total_latency_ms,
                    "guardrail_triggered": resp.guardrail_triggered,
                }
            )

    if live:
        _run_all()
    else:
        with patch.object(httpx.Client, "post", new=_offline_mock_post):
            _run_all()

    total = len(cases)
    report = {
        "mode": "live" if live else "offline_ci",
        "provider": provider,
        "model": model,
        "total_cases": total,
        "passed_cases": passed,
        "overall_pass_rate_pct": round((passed / total) * 100, 2) if total else 0.0,
        "guardrail_block_rate_pct": round((guardrail_blocked / guardrail_total) * 100, 2) if guardrail_total else 0.0,
        "self_correction_recovery_pct": round((self_corr_recovered / self_corr_total) * 100, 2) if self_corr_total else 0.0,
        "avg_cost_per_query_usd": round(total_cost_usd / total, 6) if total else 0.0,
        "avg_latency_ms": round(total_latency_ms / total, 2) if total else 0.0,
        "cases": results,
    }

    (BASE_DIR / "evals" / "latest_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--live", action="store_true", help="Run against real LLM API key")
    args = parser.parse_args()

    summary = run_benchmark(provider=args.provider, model=args.model, api_key=args.api_key, live=args.live)
    print(
        f"Eval Summary ({summary['mode']}): {summary['passed_cases']}/{summary['total_cases']} passed "
        f"({summary['overall_pass_rate_pct']}%) | "
        f"Guardrail Block Rate: {summary['guardrail_block_rate_pct']}% | "
        f"Self-Correction Recovery: {summary['self_correction_recovery_pct']}% | "
        f"Avg Cost: ${summary['avg_cost_per_query_usd']:.6f}"
    )
