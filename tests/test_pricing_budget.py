"""Unit tests for token counting, model pricing, Cost Limit, and Loop Limit circuit breakers."""

from app.agent.pricing import BudgetGuard, compute_step_cost, count_tokens, simulate_cost
from app.schemas import CostSimulationRequest


def test_token_counting_and_cost_math():
    tokens = count_tokens("SELECT category, SUM(total_amount) FROM orders GROUP BY category;")
    assert tokens > 5

    in_cost, out_cost, total = compute_step_cost(
        "gpt-4o-mini",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cached_tokens=0,
    )
    assert in_cost == 0.15
    assert out_cost == 0.60
    assert total == 0.75


def test_cost_limit_circuit_breaker_triggers_before_overspend():
    guard = BudgetGuard(
        model="gpt-4o",
        provider="openai",
        cost_limit_usd=0.001,
        max_steps=5,
    )
    # Long prompt + reserved output exceeds $0.001 on gpt-4o
    huge_prompt = "SELECT * FROM table_a JOIN table_b " * 300
    allowed, status, reason = guard.can_start_step(huge_prompt, reserved_output_tokens=200)
    assert allowed is False
    assert status == "BUDGET_EXCEEDED"
    assert "circuit breaker" in reason.lower()


def test_loop_limit_circuit_breaker_stops_infinite_retries():
    guard = BudgetGuard(
        model="gemini-2.5-flash",
        provider="gemini",
        cost_limit_usd=0.05,
        max_steps=2,
    )
    guard.record_step(input_tokens=200, output_tokens=50)
    guard.record_step(input_tokens=300, output_tokens=60)
    allowed, status, _ = guard.can_start_step("next prompt")
    assert allowed is False
    assert status == "MAX_STEPS_REACHED"


def test_cost_simulator_shows_optimization_savings():
    sim = simulate_cost(
        CostSimulationRequest(
            model="gpt-4o-mini",
            schema_tables=20,
            agent_steps=4,
            use_schema_pruning=True,
            use_prompt_caching=True,
            queries_per_day=1000,
        )
    )
    assert sim.per_query_cost_usd < sim.unoptimized_per_query_usd
    assert sim.savings_percent > 30.0
