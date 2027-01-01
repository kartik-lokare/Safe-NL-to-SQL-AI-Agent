"""Token counting, model pricing catalog, Cost Limit circuit breaker, and cost simulator."""

from dataclasses import dataclass
from functools import lru_cache

from app.config import settings
from app.schemas import CostBreakdown, CostSimulationRequest, CostSimulationResponse

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None


@dataclass(frozen=True)
class ModelRate:
    """Per-1M token pricing in USD."""

    provider: str
    input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float
    notes: str


# Reference rates per 1M tokens (USD)
MODEL_PRICING: dict[str, ModelRate] = {
    "gemini-3.5-flash-lite": ModelRate(
        provider="gemini",
        input_per_1m=0.3,
        cached_input_per_1m=0.03,
        output_per_1m=2.5,
        notes="Low-cost Gemini Flash-Lite tier.",
    ),
    "gemini-3-flash-preview": ModelRate(
        provider="gemini",
        input_per_1m=0.5,
        cached_input_per_1m=0.05,
        output_per_1m=3.0,
        notes="Gemini 3 Flash (preview).",
    ),
    "openai/gpt-oss-120b": ModelRate(
        provider="groq",
        input_per_1m=0.15,
        cached_input_per_1m=0.075,
        output_per_1m=0.6,
        notes="Open-weights 120B model on Groq.",
    ),
    "openai/gpt-oss-20b": ModelRate(
        provider="groq",
        input_per_1m=0.075,
        cached_input_per_1m=0.0375,
        output_per_1m=0.3,
        notes="Smaller, cheaper open-weights model on Groq.",
    ),
    "gemini-2.5-flash": ModelRate(
        provider="gemini",
        input_per_1m=0.15,
        cached_input_per_1m=0.0375,
        output_per_1m=0.60,
        notes="Fast Gemini Flash tier with prompt-caching discount (75% off cached input).",
    ),
    "gemini-2.5-pro": ModelRate(
        provider="gemini",
        input_per_1m=1.25,
        cached_input_per_1m=0.31,
        output_per_1m=10.00,
        notes="Reasoning-heavy Gemini Pro tier (~8x-16x cost of Flash).",
    ),
    "gpt-4o-mini": ModelRate(
        provider="openai",
        input_per_1m=0.15,
        cached_input_per_1m=0.075,
        output_per_1m=0.60,
        notes="Low-cost high-speed OpenAI model; strong default for structured tool calling.",
    ),
    "gpt-4o": ModelRate(
        provider="openai",
        input_per_1m=2.50,
        cached_input_per_1m=1.25,
        output_per_1m=10.00,
        notes="Frontier OpenAI model (~16.7x cost of gpt-4o-mini). Use only for complex joins or escalation.",
    ),
    "llama-3.3-70b-versatile": ModelRate(
        provider="groq",
        input_per_1m=0.59,
        cached_input_per_1m=0.59,
        output_per_1m=0.79,
        notes="Open-weights 70B model on Groq LPU.",
    ),
    "claude-3-5-sonnet": ModelRate(
        provider="claude",
        input_per_1m=3.00,
        cached_input_per_1m=0.30,
        output_per_1m=15.00,
        notes="Claude 3.5 Sonnet reference rates per 1M tokens.",
    ),
    "claude-3-haiku": ModelRate(
        provider="claude",
        input_per_1m=0.25,
        cached_input_per_1m=0.03,
        output_per_1m=1.25,
        notes="Claude 3 Haiku reference rates per 1M tokens.",
    ),
    "ollama-local": ModelRate(
        provider="ollama",
        input_per_1m=0.0,
        cached_input_per_1m=0.0,
        output_per_1m=0.0,
        notes="Local inference via Ollama; $0 API fee (hardware compute only).",
    ),
}


# Models offered in the UI. The sidebar and the Cost Limit Explorer both use this list.
# Every name here needs an entry in MODEL_PRICING.
MODEL_OPTIONS: dict[str, list[str]] = {
    "gemini": ["gemini-3.5-flash-lite", "gemini-3-flash-preview"],
    "openai": ["gpt-4o-mini", "gpt-4o"],
    "groq": ["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
}


@lru_cache(maxsize=1)
def _get_encoding():
    if tiktoken is None:
        return None
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    """Count tokens deterministically using tiktoken with a character-based fallback."""
    if not text:
        return 0
    enc = _get_encoding()
    if enc is not None:
        return len(enc.encode(text))
    return max(1, (len(text) + 3) // 4)


def get_model_rate(model_name: str) -> ModelRate:
    """Return pricing rates for the requested model, falling back to gpt-4o-mini baseline."""
    return MODEL_PRICING.get(model_name, MODEL_PRICING["gpt-4o-mini"])


def compute_step_cost(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
) -> tuple[float, float, float]:
    """Compute (input_cost_usd, output_cost_usd, total_cost_usd) for a single LLM call."""
    rate = get_model_rate(model_name)
    uncached_input = max(0, input_tokens - cached_tokens)
    input_cost = (
        (uncached_input / 1_000_000) * rate.input_per_1m
        + (cached_tokens / 1_000_000) * rate.cached_input_per_1m
    )
    output_cost = (output_tokens / 1_000_000) * rate.output_per_1m
    total = input_cost + output_cost
    return round(input_cost, 8), round(output_cost, 8), round(total, 8)


class BudgetGuard:
    """
    Pre-flight and post-flight Cost Limit + Loop Limit circuit breaker.

    Prevents runaway agent bills by checking remaining USD budget and remaining step
    allowance BEFORE invoking the LLM on each loop iteration.
    """

    def __init__(
        self,
        model: str,
        provider: str,
        cost_limit_usd: float,
        max_steps: int,
    ) -> None:
        self.model = model
        self.provider = provider
        self.cost_limit_usd = min(cost_limit_usd, settings.hard_max_cost_limit_usd)
        self.max_steps = min(max_steps, settings.hard_max_steps)

        self.steps_executed = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0
        self.input_cost_usd = 0.0
        self.output_cost_usd = 0.0
        self.total_cost_usd = 0.0

    def can_start_step(
        self,
        prompt_text: str,
        cached_prefix_tokens: int = 0,
        reserved_output_tokens: int = 160,
    ) -> tuple[bool, str, str]:
        """
        Check whether the next agent iteration is allowed under Loop Limit & Cost Limit.

        Returns (allowed, stop_status, reason).
        """
        if self.steps_executed >= self.max_steps:
            return (
                False,
                "MAX_STEPS_REACHED",
                f"Loop limit reached ({self.steps_executed}/{self.max_steps} steps).",
            )

        est_input = count_tokens(prompt_text)
        _, _, est_step_cost = compute_step_cost(
            self.model,
            input_tokens=est_input,
            output_tokens=reserved_output_tokens,
            cached_tokens=min(cached_prefix_tokens, est_input),
        )
        projected_total = self.total_cost_usd + est_step_cost

        if projected_total > self.cost_limit_usd:
            return (
                False,
                "BUDGET_EXCEEDED",
                (
                    f"Pre-flight Cost Limit circuit breaker triggered: projected run cost "
                    f"${projected_total:.6f} exceeds limit ${self.cost_limit_usd:.6f}."
                ),
            )

        return True, "", ""

    def record_step(
        self,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
    ) -> tuple[float, bool]:
        """
        Record actual token usage and cost for a completed step.

        Returns (step_cost_usd, exceeded_after_step).
        """
        in_cost, out_cost, step_cost = compute_step_cost(
            self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=min(cached_tokens, input_tokens),
        )
        self.steps_executed += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cached_tokens += min(cached_tokens, input_tokens)
        self.input_cost_usd += in_cost
        self.output_cost_usd += out_cost
        self.total_cost_usd += step_cost

        exceeded = self.total_cost_usd > self.cost_limit_usd
        return round(step_cost, 8), exceeded

    def to_breakdown(self) -> CostBreakdown:
        total_usd = round(self.total_cost_usd, 6)
        return CostBreakdown(
            model=self.model,
            provider=self.provider,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.input_tokens + self.output_tokens,
            cached_tokens=self.cached_tokens,
            input_cost_usd=round(self.input_cost_usd, 6),
            output_cost_usd=round(self.output_cost_usd, 6),
            total_cost_usd=total_usd,
            total_cost_inr=round(total_usd * settings.usd_to_inr_rate, 4),
        )


def simulate_cost(req: CostSimulationRequest) -> CostSimulationResponse:
    """
    Educational simulator comparing optimized vs unoptimized agent configurations.
    Demonstrates the exact mathematical levers that increase or decrease AI agent cost.
    """
    base_system_tokens = 320
    tokens_per_table = 95

    # Unoptimized baseline: dumps all tables every turn, no caching, extra retry step
    unopt_tables_tokens = req.schema_tables * tokens_per_table
    unopt_steps = req.agent_steps
    unopt_input_tokens = 0
    for s in range(unopt_steps):
        # Context grows every ReAct step (history accumulation)
        unopt_input_tokens += base_system_tokens + unopt_tables_tokens + (s * 240)
    unopt_output_tokens = unopt_steps * req.avg_output_tokens_per_step
    _, _, unopt_cost = compute_step_cost(
        req.model,
        input_tokens=unopt_input_tokens,
        output_tokens=unopt_output_tokens,
        cached_tokens=0,
    )

    # Optimized configuration
    effective_tables = min(req.schema_tables, 3) if req.use_schema_pruning else req.schema_tables
    opt_schema_tokens = effective_tables * tokens_per_table
    opt_input_tokens = 0
    opt_cached_tokens = 0
    for s in range(req.agent_steps):
        step_in = base_system_tokens + opt_schema_tokens + (s * 180)
        opt_input_tokens += step_in
        if req.use_prompt_caching and s > 0:
            opt_cached_tokens += base_system_tokens + opt_schema_tokens

    opt_output_tokens = req.agent_steps * req.avg_output_tokens_per_step
    _, _, opt_cost = compute_step_cost(
        req.model,
        input_tokens=opt_input_tokens,
        output_tokens=opt_output_tokens,
        cached_tokens=opt_cached_tokens,
    )

    savings_pct = ((unopt_cost - opt_cost) / unopt_cost * 100.0) if unopt_cost > 0 else 0.0
    daily_cost = opt_cost * req.queries_per_day
    monthly_cost = daily_cost * 30.0

    drivers = [
        f"Schema Size: {req.schema_tables} tables -> {'pruned to ~3 relevant tables' if req.use_schema_pruning else 'all tables sent every turn (higher input tokens)'}.",
        f"Agent Loop Depth: {req.agent_steps} steps (each step re-sends conversation history, causing quadratic token growth).",
        f"Prompt Caching: {'enabled (50-75% discount on repeated system/schema prefix after step 1)' if req.use_prompt_caching else 'disabled (paying full price for repeated prefix)'}.",
        f"Model Choice: {req.model} (output tokens are typically 3x-4x more expensive per token than input tokens).",
    ]

    return CostSimulationResponse(
        model=req.model,
        per_query_cost_usd=round(opt_cost, 6),
        per_query_cost_inr=round(opt_cost * settings.usd_to_inr_rate, 4),
        daily_cost_usd=round(daily_cost, 4),
        monthly_cost_usd=round(monthly_cost, 2),
        unoptimized_per_query_usd=round(unopt_cost, 6),
        savings_percent=round(max(0.0, savings_pct), 2),
        estimated_input_tokens=opt_input_tokens,
        estimated_output_tokens=opt_output_tokens,
        cost_drivers=drivers,
    )
