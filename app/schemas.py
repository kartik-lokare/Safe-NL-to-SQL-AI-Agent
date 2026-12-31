"""Structured Pydantic schemas for API requests, agent plans, traces, and cost accounting."""

from typing import Any, Literal
from pydantic import BaseModel, Field


class AgentToolDecision(BaseModel):
    """Structured decision emitted by the LLM planner at each reasoning step."""

    thought: str = Field(..., description="Brief reasoning for the next action.")
    action: Literal["list_tables", "describe_table", "run_readonly_sql", "final_answer"]
    action_input: str = Field(
        default="",
        description="Table name for describe_table, SQL query for run_readonly_sql, or empty string.",
    )
    final_answer: str = Field(
        default="",
        description="Natural language answer when action == 'final_answer'.",
    )
    chart_type: Literal["none", "bar", "line", "pie"] = Field(
        default="none",
        description="Suggested visualization type for the Streamlit UI.",
    )


class CostBreakdown(BaseModel):
    """Detailed token & cost accounting for a single step or full run."""

    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    input_cost_usd: float = 0.0
    output_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    total_cost_inr: float = 0.0


class StepTrace(BaseModel):
    """Audit record for one iteration of the ReAct agent loop."""

    step_number: int
    thought: str
    action: str
    action_input: str
    observation_preview: str
    success: bool
    latency_ms: float
    step_cost_usd: float
    cumulative_cost_usd: float
    input_tokens: int
    output_tokens: int


class SQLValidationResult(BaseModel):
    """Result of the AST + policy SQL guardrail check."""

    is_safe: bool
    sanitized_sql: str = ""
    reason: str = ""
    blocked_rule: str = ""


class QueryRequest(BaseModel):
    """Request payload for POST /query."""

    question: str = Field(..., min_length=3, max_length=600)
    provider: Literal["gemini", "openai", "groq", "claude", "ollama"] = Field(
        default="gemini",
        description="Real LLM provider: gemini | openai | groq | claude | ollama",
    )
    model: str = Field(default="gemini-2.5-flash")
    cost_limit_usd: float = Field(default=0.02, ge=0.0001, le=0.25)
    max_steps: int = Field(default=5, ge=1, le=10)
    max_rows: int = Field(default=50, ge=1, le=200)
    enable_prompt_cache: bool = Field(
        default=True,
        description="Applies prompt-caching discount pricing on repeated system/schema prefix.",
    )
    api_key: str | None = Field(
        default=None,
        description="Per-request LLM API key (never logged or stored).",
    )


class QueryResponse(BaseModel):
    """Response payload returned by POST /query."""

    status: Literal[
        "SUCCESS",
        "BLOCKED_BY_GUARDRAIL",
        "BUDGET_EXCEEDED",
        "MAX_STEPS_REACHED",
        "LLM_ERROR",
    ]
    question: str
    answer: str
    sql_used: str = ""
    rows: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    row_count: int = 0
    chart_type: Literal["none", "bar", "line", "pie"] = "none"
    steps_taken: int = 0
    max_steps: int = 5
    cost_limit_usd: float = 0.02
    cost_breakdown: CostBreakdown
    total_latency_ms: float = 0.0
    self_corrected: bool = False
    guardrail_triggered: str = ""
    traces: list[StepTrace] = Field(default_factory=list)


class CostSimulationRequest(BaseModel):
    """Request payload for POST /budget-simulator to see what increases/decreases cost."""

    model: str = "gemini-2.5-flash"
    schema_tables: int = Field(default=5, ge=1, le=100)
    agent_steps: int = Field(default=3, ge=1, le=15)
    avg_output_tokens_per_step: int = Field(default=140, ge=30, le=2000)
    use_schema_pruning: bool = True
    use_prompt_caching: bool = True
    queries_per_day: int = Field(default=1000, ge=1, le=1000000)


class CostSimulationResponse(BaseModel):
    """Detailed comparison of optimized vs unoptimized agent cost."""

    model: str
    per_query_cost_usd: float
    per_query_cost_inr: float
    daily_cost_usd: float
    monthly_cost_usd: float
    unoptimized_per_query_usd: float
    savings_percent: float
    estimated_input_tokens: int
    estimated_output_tokens: int
    cost_drivers: list[str]
