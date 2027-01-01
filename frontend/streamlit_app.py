"""Clean Streamlit Dashboard for the Safe NL-to-SQL Generative AI Agent & MCP Server."""

import html
import os

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st


BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Safe NL-to-SQL AI Agent",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .sql-box {
        background: #0f172a;
        color: #e2e8f0;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 12px 16px;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 13px;
        line-height: 1.5;
        white-space: pre-wrap;
        word-break: break-word;
        margin: 6px 0 14px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_code_box(text: str) -> None:
    """Render monospace SQL/code safely without dynamic JS chunk dependencies."""
    st.markdown(f"<pre class='sql-box'><code>{html.escape(text)}</code></pre>", unsafe_allow_html=True)


def api_get(path: str):
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(f"{BACKEND_URL}{path}")
        resp.raise_for_status()
        return resp.json()


def api_post(path: str, payload: dict):
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(f"{BACKEND_URL}{path}", json=payload)
        resp.raise_for_status()
        return resp.json()


# ------------------------------------------------------------------
# Header & Backend Health Check
# ------------------------------------------------------------------
st.title("🛡️ Safe NL-to-SQL AI Agent")
st.caption(
    "Real Generative AI Analytics Agent | FastAPI + Streamlit | AST SQL Guardrails (sqlglot) | "
    "PII Protection | Cost Limit & Loop Limit Circuit Breakers"
)

try:
    health = api_get("/health")
    schema_data = api_get("/schema")
    pricing_info = api_get("/pricing")
except Exception as exc:
    st.error(
        f"Cannot connect to FastAPI backend at `{BACKEND_URL}`. "
        f"Start the app with `python run.py`.\n\nError: {exc}"
    )
    st.stop()


# ------------------------------------------------------------------
# Sidebar: Real LLM Provider, API Key, Cost Limit & Loop Limit
# ------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ LLM & Budget Settings")

    provider = st.selectbox(
        "LLM Provider",
        options=["gemini", "openai", "groq"],
        index=0,
    )
    model_options = pricing_info["model_options"]
    model = st.selectbox("Model", options=model_options[provider])

    configured = health.get("configured_providers", {})
    if provider != "ollama":
        env_key_name = {
            "gemini": "GEMINI_API_KEY",
            "openai": "OPENAI_API_KEY",
            "groq": "GROQ_API_KEY",
        }[provider]
        if configured.get(provider):
            st.caption(f"✅ `{env_key_name}` loaded from `.env`")
        else:
            st.warning(f"Add `{env_key_name}` in `.env` to run queries.")

    st.divider()
    cost_limit_usd = st.slider(
        "Cost Limit per Query (USD)",
        min_value=0.0005,
        max_value=0.1000,
        value=0.0200,
        step=0.0005,
        format="$%.4f",
        help="Circuit breaker stops the agent if projected cost exceeds this budget.",
    )
    st.caption(f"≈ ₹{cost_limit_usd * 85.0:.2f} INR budget cap per query")

    max_steps = st.slider(
        "Loop Limit (Max Agent Steps)",
        min_value=1,
        max_value=8,
        value=5,
        help="Maximum ReAct tool-calling iterations before stopping.",
    )


# ------------------------------------------------------------------
# Main Tabs (Clean 3-Tab Layout)
# ------------------------------------------------------------------
tab_agent, tab_cost, tab_schema = st.tabs(
    [
        "🤖 Ask AI Analyst",
        "💰 Cost Limit Explorer",
        "🗄️ Schema & Guardrails",
    ]
)


# ------------------------------------------------------------------
# TAB 1: Real AI Analyst Query Runner
# ------------------------------------------------------------------
with tab_agent:
    question = st.text_input(
        "Ask a question about your database:",
        placeholder="e.g., Which product category generated the highest revenue and units sold?",
    )
    run_btn = st.button("🚀 Ask AI Agent", type="primary", width="content")

    if run_btn:
        if not question.strip():
            st.warning("Please type a question first.")
        else:
            res = api_post(
                "/query",
                {
                    "question": question.strip(),
                    "provider": provider,
                    "model": model,
                    "cost_limit_usd": cost_limit_usd,
                    "max_steps": max_steps,
                    "max_rows": 50,
                    "enable_prompt_cache": True,
                },
            )
            st.session_state["last_result"] = res

    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        status = res["status"]

        if status == "SUCCESS":
            extra = " (Self-Corrected from SQL Error)" if res.get("self_corrected") else ""
            st.success(f"✅ {status}{extra}")
        elif status == "BLOCKED_BY_GUARDRAIL":
            st.error(f"🛡️ {status} — Rule: `{res.get('guardrail_triggered')}`")
        elif status in ("BUDGET_EXCEEDED", "MAX_STEPS_REACHED"):
            st.warning(f"⏱️ Circuit Breaker: {status}")
        else:
            st.error(f"❌ {status}")

        st.markdown(f"### Answer\n{res['answer']}")

        cb = res["cost_breakdown"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Steps Used", f"{res['steps_taken']} / {res['max_steps']}")
        m2.metric("Actual Cost", f"${cb['total_cost_usd']:.6f}", f"₹{cb['total_cost_inr']:.4f}")
        m3.metric("Tokens (In / Out)", f"{cb['input_tokens']} / {cb['output_tokens']}", f"Cached: {cb['cached_tokens']}")
        m4.metric("Latency", f"{res['total_latency_ms']:.0f} ms")

        if res.get("sql_used"):
            st.markdown("**SQL Executed / Inspected by Guardrail:**")
            render_code_box(res["sql_used"])

        rows = res.get("rows") or []
        if rows:
            df = pd.DataFrame(rows)
            c_tbl, c_viz = st.columns([1.1, 1.0])
            with c_tbl:
                st.markdown(f"**Result Data ({res['row_count']} rows)**")
                st.dataframe(df, width="stretch")

            with c_viz:
                chart_type = res.get("chart_type", "none")
                num_cols = df.select_dtypes(include="number").columns.tolist()
                cat_cols = [c for c in df.columns if c not in num_cols]
                if chart_type != "none" and num_cols and cat_cols:
                    st.markdown("**Visualization**")
                    x_col = cat_cols[0]
                    y_col = num_cols[0]
                    if chart_type == "line":
                        fig = px.line(df, x=x_col, y=y_col, markers=True)
                    elif chart_type == "pie":
                        fig = px.pie(df, names=x_col, values=y_col)
                    else:
                        fig = px.bar(df, x=x_col, y=y_col)
                    fig.update_layout(margin=dict(l=10, r=10, t=25, b=10), height=320)
                    # Load Plotly from its CDN instead of Streamlit's lazily loaded chart chunk
                    st.iframe(fig.to_html(include_plotlyjs="cdn", full_html=True), height=340)

        st.markdown("### 🔍 Step-by-Step ReAct Trace")
        for trace in res.get("traces", []):
            icon = "✅" if trace["success"] else "🛑"
            title = (
                f"{icon} Step {trace['step_number']}: `{trace['action']}` "
                f"— ${trace['step_cost_usd']:.6f} "
                f"(Total: ${trace['cumulative_cost_usd']:.6f} | "
                f"{trace['input_tokens']} in / {trace['output_tokens']} out)"
            )
            with st.expander(title, expanded=not trace["success"]):
                st.markdown(f"**Thought:** {trace['thought']}")
                if trace["action_input"]:
                    render_code_box(trace["action_input"])
                st.markdown(f"**Observation:** {trace['observation_preview']}")


# ------------------------------------------------------------------
# TAB 2: Cost Limit Explorer
# ------------------------------------------------------------------
with tab_cost:
    st.subheader("💰 Cost Limit Explorer: What Increases or Decreases Agent Cost?")
    st.markdown(
        "Adjust these parameters to see how schema size, loop retries, prompt caching, and model tier "
        "change your real per-query and monthly LLM spend."
    )

    model_tiers = [name for names in model_options.values() for name in names]
    c1, c2, c3 = st.columns(3)
    with c1:
        sim_model = st.selectbox(
            "Model Tier",
            options=model_tiers,
            index=model_tiers.index(model),
            key=f"sim_model_{model}",
        )
        sim_tables = st.slider("Database Tables in Schema", 1, 50, 12)
    with c2:
        sim_steps = st.slider("Agent Loop Steps (incl. retries)", 1, 10, 4)
        sim_out_tokens = st.slider("Avg Output Tokens per Step", 50, 600, 150, step=10)
    with c3:
        sim_qpd = st.number_input("Queries per Day", min_value=10, max_value=500000, value=2000, step=100)
        use_pruning = st.checkbox("Schema Pruning (top-3 relevant tables)", value=True)
        use_caching = st.checkbox("Prompt Caching (discount repeated prefix)", value=True)

    sim_res = api_post(
        "/budget-simulator",
        {
            "model": sim_model,
            "schema_tables": sim_tables,
            "agent_steps": sim_steps,
            "avg_output_tokens_per_step": sim_out_tokens,
            "use_schema_pruning": use_pruning,
            "use_prompt_caching": use_caching,
            "queries_per_day": int(sim_qpd),
        },
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Optimized Cost / Query", f"${sim_res['per_query_cost_usd']:.6f}", f"₹{sim_res['per_query_cost_inr']:.4f}")
    k2.metric("Unoptimized Cost / Query", f"${sim_res['unoptimized_per_query_usd']:.6f}")
    k3.metric("Cost Reduction", f"{sim_res['savings_percent']:.1f}%")
    k4.metric("Monthly Spend", f"${sim_res['monthly_cost_usd']:.2f}", f"₹{sim_res['monthly_cost_usd'] * 85:,.0f}")

    rows_cost = [
        ("Unoptimized (Full Schema + No Cache)", sim_res["unoptimized_per_query_usd"], "#ef4444"),
        ("Your Configured Agent", sim_res["per_query_cost_usd"], "#22c55e"),
    ]
    top = max(value for _, value, _ in rows_cost) or 1
    for label, value, color in rows_cost:
        st.markdown(
            f"<div>{label}: <b>${value:.6f}</b></div>"
            f"<div style='background:{color};height:18px;border-radius:4px;"
            f"width:{value / top * 100:.1f}%;margin-bottom:12px'></div>",
            unsafe_allow_html=True,
        )

    for driver in sim_res["cost_drivers"]:
        st.markdown(f"- {driver}")

    st.markdown("### Reference Model Pricing (per 1M Tokens)")
    ui_prices = pd.DataFrame(pricing_info["models"])
    ui_prices = ui_prices[ui_prices["model"].isin(model_tiers)]
    st.markdown(ui_prices.to_html(index=False), unsafe_allow_html=True)


# ------------------------------------------------------------------
# TAB 3: Schema, Guardrails & MCP Tools (Read-Only Reference)
# ------------------------------------------------------------------
with tab_schema:
    st.subheader("🗄️ Database Schema & PII Protection Policy")
    st.caption(f"Database: `{schema_data['database']}` | Blocked PII columns: `{', '.join(schema_data['blocked_pii_columns'])}`")

    for tbl in schema_data["tables"]:
        with st.expander(f"{tbl['table']} ({tbl['row_count']} rows)", expanded=False):
            cols_df = pd.DataFrame(tbl["columns"])
            st.dataframe(cols_df, width="stretch")

    st.divider()
    st.subheader("🧩 MCP Server Tool Registry")
    mcp_info = api_get("/mcp/tools")
    st.dataframe(pd.DataFrame(mcp_info["tools"]), width="stretch")
