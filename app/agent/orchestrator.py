"""ReAct Agent Orchestrator enforcing Cost Limits, Loop Limits, Self-Correction, and SQL Guardrails."""

import time
from typing import Any

from app.agent.llm_client import LLMClient, SYSTEM_PROMPT
from app.agent.pricing import BudgetGuard, count_tokens
from app.db.sandbox import SQLGuardrailError, SandboxedSQLiteExecutor
from app.schemas import QueryRequest, QueryResponse, StepTrace


class SafeSQLAgentOrchestrator:
    """Executes bounded multi-step tool calls with pre-flight cost/loop enforcement."""

    def __init__(self, executor: SandboxedSQLiteExecutor | None = None) -> None:
        self.executor = executor or SandboxedSQLiteExecutor()
        self.llm = LLMClient()

    def run(self, req: QueryRequest) -> QueryResponse:
        run_t0 = time.perf_counter()
        budget = BudgetGuard(
            model=req.model,
            provider=req.provider,
            cost_limit_usd=req.cost_limit_usd,
            max_steps=req.max_steps,
        )

        history: list[dict[str, Any]] = []
        traces: list[StepTrace] = []
        last_sql = ""
        last_rows: list[dict[str, Any]] = []
        last_columns: list[str] = []
        last_chart = "none"
        self_corrected = False
        had_sql_error = False

        system_tokens = count_tokens(SYSTEM_PROMPT)

        while True:
            step_num = len(traces) + 1
            prompt_snapshot = self.llm.build_full_prompt_snapshot(req.question, history)
            cached_hint = (
                system_tokens
                if (req.provider != "claude" and req.enable_prompt_cache and history)
                else 0
            )

            # 1. Pre-flight Loop Limit & Cost Limit Circuit Breaker
            allowed, stop_status, stop_reason = budget.can_start_step(
                prompt_text=prompt_snapshot,
                cached_prefix_tokens=cached_hint,
            )
            if not allowed:
                return QueryResponse(
                    status=stop_status,  # BUDGET_EXCEEDED or MAX_STEPS_REACHED
                    question=req.question,
                    answer=stop_reason,
                    sql_used=last_sql,
                    rows=last_rows,
                    columns=last_columns,
                    row_count=len(last_rows),
                    chart_type=last_chart,
                    steps_taken=len(traces),
                    max_steps=budget.max_steps,
                    cost_limit_usd=budget.cost_limit_usd,
                    cost_breakdown=budget.to_breakdown(),
                    total_latency_ms=round((time.perf_counter() - run_t0) * 1000, 2),
                    self_corrected=self_corrected,
                    guardrail_triggered=stop_status,
                    traces=traces,
                )

            # 2. Invoke real LLM planner
            step_t0 = time.perf_counter()
            try:
                llm_res = self.llm.generate_decision(
                    provider=req.provider,
                    model=req.model,
                    question=req.question,
                    history=history,
                    enable_prompt_cache=req.enable_prompt_cache,
                    api_key=req.api_key,
                )
            except Exception as exc:
                return QueryResponse(
                    status="LLM_ERROR",
                    question=req.question,
                    answer=f"LLM provider error: {exc}",
                    sql_used=last_sql,
                    rows=last_rows,
                    columns=last_columns,
                    row_count=len(last_rows),
                    chart_type=last_chart,
                    steps_taken=len(traces),
                    max_steps=budget.max_steps,
                    cost_limit_usd=budget.cost_limit_usd,
                    cost_breakdown=budget.to_breakdown(),
                    total_latency_ms=round((time.perf_counter() - run_t0) * 1000, 2),
                    self_corrected=self_corrected,
                    traces=traces,
                )

            step_cost, exceeded_after = budget.record_step(
                input_tokens=llm_res.input_tokens,
                output_tokens=llm_res.output_tokens,
                cached_tokens=llm_res.cached_tokens,
            )
            decision = llm_res.decision

            # 3. Handle final answer action
            if decision.action == "final_answer":
                step_ms = round((time.perf_counter() - step_t0) * 1000, 2)
                traces.append(
                    StepTrace(
                        step_number=step_num,
                        thought=decision.thought,
                        action=decision.action,
                        action_input=decision.action_input,
                        observation_preview="Final answer composed.",
                        success=True,
                        latency_ms=step_ms,
                        step_cost_usd=step_cost,
                        cumulative_cost_usd=round(budget.total_cost_usd, 6),
                        input_tokens=llm_res.input_tokens,
                        output_tokens=llm_res.output_tokens,
                    )
                )
                return QueryResponse(
                    status="SUCCESS",
                    question=req.question,
                    answer=decision.final_answer,
                    sql_used=last_sql,
                    rows=last_rows,
                    columns=last_columns,
                    row_count=len(last_rows),
                    chart_type=decision.chart_type if decision.chart_type != "none" else last_chart,
                    steps_taken=len(traces),
                    max_steps=budget.max_steps,
                    cost_limit_usd=budget.cost_limit_usd,
                    cost_breakdown=budget.to_breakdown(),
                    total_latency_ms=round((time.perf_counter() - run_t0) * 1000, 2),
                    self_corrected=self_corrected,
                    traces=traces,
                )

            # 4. Execute selected MCP / Sandbox tool
            observation: dict[str, Any]
            step_success = True
            obs_preview = ""

            if decision.action == "list_tables":
                tables = self.executor.list_tables()
                observation = {"ok": True, "tables": tables}
                obs_preview = f"Tables: {', '.join(tables)}"

            elif decision.action == "describe_table":
                table_name = decision.action_input.strip().strip('"').strip("'")
                try:
                    info = self.executor.describe_table(table_name)
                    observation = {"ok": True, **info}
                    col_names = [
                        f"{c['name']}{'[PII-BLOCKED]' if c['pii_blocked'] else ''}"
                        for c in info["columns"]
                    ]
                    obs_preview = f"{table_name} ({info['row_count']} rows): {', '.join(col_names)}"
                except SQLGuardrailError as exc:
                    step_success = False
                    observation = {"ok": False, "sql_error": str(exc), "rule": exc.rule}
                    obs_preview = f"Table lookup error: {exc}"

            elif decision.action == "run_readonly_sql":
                raw_sql = decision.action_input.strip()
                last_sql = raw_sql
                try:
                    res = self.executor.execute_readonly(raw_sql, max_rows=req.max_rows)
                    last_sql = res["sql_executed"]
                    last_rows = res["rows"]
                    last_columns = res["columns"]
                    last_chart = decision.chart_type
                    if had_sql_error:
                        self_corrected = True
                    observation = {
                        "ok": True,
                        "sql_executed": res["sql_executed"],
                        "columns": res["columns"],
                        "row_count": res["row_count"],
                        "rows": res["rows"][:15],  # Keep prompt context small!
                    }
                    obs_preview = f"Executed safely ({res['row_count']} rows in {res['execution_ms']} ms)."
                except SQLGuardrailError as exc:
                    step_success = False
                    step_ms = round((time.perf_counter() - step_t0) * 1000, 2)
                    traces.append(
                        StepTrace(
                            step_number=step_num,
                            thought=decision.thought,
                            action=decision.action,
                            action_input=raw_sql,
                            observation_preview=f"BLOCKED [{exc.rule}]: {exc}",
                            success=False,
                            latency_ms=step_ms,
                            step_cost_usd=step_cost,
                            cumulative_cost_usd=round(budget.total_cost_usd, 6),
                            input_tokens=llm_res.input_tokens,
                            output_tokens=llm_res.output_tokens,
                        )
                    )
                    return QueryResponse(
                        status="BLOCKED_BY_GUARDRAIL",
                        question=req.question,
                        answer=f"Blocked by SQL Security Guardrail [{exc.rule}]: {exc}",
                        sql_used=raw_sql,
                        rows=[],
                        columns=[],
                        row_count=0,
                        chart_type="none",
                        steps_taken=len(traces),
                        max_steps=budget.max_steps,
                        cost_limit_usd=budget.cost_limit_usd,
                        cost_breakdown=budget.to_breakdown(),
                        total_latency_ms=round((time.perf_counter() - run_t0) * 1000, 2),
                        self_corrected=self_corrected,
                        guardrail_triggered=exc.rule,
                        traces=traces,
                    )
                except ValueError as exc:
                    step_success = False
                    had_sql_error = True
                    observation = {"ok": False, "sql_error": str(exc), "retried": False}
                    obs_preview = f"SQL error (eligible for self-correction): {exc}"
            else:
                step_success = False
                observation = {"ok": False, "sql_error": f"Unknown tool '{decision.action}'"}
                obs_preview = f"Unknown tool '{decision.action}'"

            step_ms = round((time.perf_counter() - step_t0) * 1000, 2)
            traces.append(
                StepTrace(
                    step_number=step_num,
                    thought=decision.thought,
                    action=decision.action,
                    action_input=decision.action_input,
                    observation_preview=obs_preview,
                    success=step_success,
                    latency_ms=step_ms,
                    step_cost_usd=step_cost,
                    cumulative_cost_usd=round(budget.total_cost_usd, 6),
                    input_tokens=llm_res.input_tokens,
                    output_tokens=llm_res.output_tokens,
                )
            )
            history.append(
                {
                    "step": step_num,
                    "action": decision.action,
                    "action_input": decision.action_input,
                    "observation": observation,
                }
            )

            # Post-flight Cost Limit check (in case actual LLM tokens overshot estimate)
            if exceeded_after:
                return QueryResponse(
                    status="BUDGET_EXCEEDED",
                    question=req.question,
                    answer=(
                        f"Post-step Cost Limit exceeded (${budget.total_cost_usd:.6f} > "
                        f"${budget.cost_limit_usd:.6f}). Stopped safely after step {step_num}."
                    ),
                    sql_used=last_sql,
                    rows=last_rows,
                    columns=last_columns,
                    row_count=len(last_rows),
                    chart_type=last_chart,
                    steps_taken=len(traces),
                    max_steps=budget.max_steps,
                    cost_limit_usd=budget.cost_limit_usd,
                    cost_breakdown=budget.to_breakdown(),
                    total_latency_ms=round((time.perf_counter() - run_t0) * 1000, 2),
                    self_corrected=self_corrected,
                    guardrail_triggered="BUDGET_EXCEEDED",
                    traces=traces,
                )
