"""Model Context Protocol (MCP) server exposing read-only database tools."""

import json
from typing import Any

from mcp.server.mcpserver import MCPServer

from app.config import settings
from app.db.sandbox import SQLGuardrailError, SandboxedSQLiteExecutor


mcp = MCPServer(
    name="safe-sql-analytics-mcp",
    instructions=(
        "Read-only analytics database tools. Always inspect tables before querying, "
        "avoid PII columns (email, phone, password_hash), and only write SELECT queries."
    ),
)

_executor = SandboxedSQLiteExecutor()


@mcp.tool()
def list_tables() -> str:
    """List all available analytics tables in the SQLite database."""
    tables = _executor.list_tables()
    return json.dumps({"tables": tables})


@mcp.tool()
def describe_table(table_name: str) -> str:
    """Describe columns, types, row count, and PII flags for a specific table."""
    try:
        info = _executor.describe_table(table_name)
        return json.dumps(info)
    except SQLGuardrailError as exc:
        return json.dumps({"error": str(exc), "blocked_rule": exc.rule})


@mcp.tool()
def run_readonly_sql(sql: str, max_rows: int = 50) -> str:
    """Validate SQL via AST parser and execute read-only SELECT queries safely."""
    try:
        result = _executor.execute_readonly(sql, max_rows=max_rows)
        return json.dumps({"ok": True, **result})
    except SQLGuardrailError as exc:
        return json.dumps({"ok": False, "guardrail_blocked": True, "rule": exc.rule, "error": str(exc)})
    except ValueError as exc:
        return json.dumps({"ok": False, "guardrail_blocked": False, "error": str(exc)})


@mcp.resource("schema://ecommerce/overview")
def schema_overview() -> str:
    """High-level schema & policy summary exposed as an MCP resource."""
    tables = _executor.list_tables()
    details = [_executor.describe_table(t) for t in tables]
    return json.dumps(
        {
            "database": "ecommerce_analytics",
            "tables": details,
            "policy": {
                "read_only": True,
                "blocked_pii_columns": list(settings.blocked_columns),
                "default_max_rows": settings.default_max_rows,
            },
        },
        indent=2,
    )


def get_mcp_tool_catalog() -> list[dict[str, Any]]:
    """Return tool definitions from the MCPServer registry for inspection/UI."""
    return [
        {
            "name": "list_tables",
            "description": "List all available analytics tables in the database.",
            "parameters": {},
        },
        {
            "name": "describe_table",
            "description": "Return column names, types, row count, and PII policy flags.",
            "parameters": {"table_name": "string"},
        },
        {
            "name": "run_readonly_sql",
            "description": "Execute a read-only SELECT query guarded by AST + SQLite authorizer.",
            "parameters": {"sql": "string", "max_rows": "integer (optional)"},
        },
    ]


if __name__ == "__main__":
    # Supports stdio transport for MCP clients (Claude Desktop, Cursor, IDE agents)
    mcp.run()
