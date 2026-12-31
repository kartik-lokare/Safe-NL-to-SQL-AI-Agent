"""Defense-in-depth SQL validation and read-only sandboxed execution."""

from pathlib import Path
import sqlite3
import time
from typing import Any

import sqlglot
from sqlglot import exp

from app.config import settings
from app.db.seed_db import seed_database
from app.schemas import SQLValidationResult


ALLOWED_ROOT_EXPRESSIONS = (exp.Select, exp.Union, exp.Subquery)
FORBIDDEN_SYSTEM_TABLES = {
    "sqlite_master",
    "sqlite_schema",
    "sqlite_temp_master",
    "sqlite_temp_schema",
}


class SQLGuardrailError(Exception):
    """Raised when a SQL query violates security or safety policies."""

    def __init__(self, message: str, rule: str) -> None:
        super().__init__(message)
        self.rule = rule


def validate_and_sanitize_sql(
    raw_sql: str,
    max_rows: int | None = None,
) -> SQLValidationResult:
    """
    Validate LLM-generated SQL using AST parsing (`sqlglot`) before execution.

    Layers checked here:
    1. Non-empty & single-statement check (blocks stacked queries like `; DROP TABLE`).
    2. Read-only AST root check (only SELECT / WITH CTE / UNION allowed).
    3. Forbidden node check (blocks Command, Insert, Update, Delete, Drop, Create, Alter, Pragma).
    4. System table check (blocks sqlite_master / sqlite_schema enumeration).
    5. PII column protection (blocks email, phone, password_hash and `SELECT * FROM customers`).
    6. Automatic LIMIT injection / clamping so queries cannot dump huge tables.
    """
    limit_cap = min(max_rows or settings.default_max_rows, settings.hard_max_rows)
    cleaned = raw_sql.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if not cleaned:
        return SQLValidationResult(
            is_safe=False,
            reason="SQL query cannot be empty.",
            blocked_rule="EMPTY_SQL",
        )

    try:
        parsed_list = sqlglot.parse(cleaned, read="sqlite")
    except sqlglot.errors.ParseError as exc:
        return SQLValidationResult(
            is_safe=False,
            reason=f"SQL syntax error: {exc}",
            blocked_rule="SYNTAX_ERROR",
        )

    if len(parsed_list) != 1 or parsed_list[0] is None:
        return SQLValidationResult(
            is_safe=False,
            reason="Only a single SQL statement is permitted (stacked queries are blocked).",
            blocked_rule="MULTI_STATEMENT_BLOCKED",
        )

    tree = parsed_list[0]

    # Check root statement type (WITH CTEs live inside Select/Union nodes in sqlglot)
    if not isinstance(tree, ALLOWED_ROOT_EXPRESSIONS):
        return SQLValidationResult(
            is_safe=False,
            reason=(
                f"Only read-only SELECT queries are allowed; "
                f"detected disallowed statement type '{type(tree).__name__}'."
            ),
            blocked_rule="NON_SELECT_STATEMENT",
        )

    # Walk AST to detect any nested write/DDL/command nodes
    forbidden_nodes = (
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Drop,
        exp.Create,
        exp.Alter,
        exp.Command,
        exp.Pragma,
    )
    for node in tree.walk():
        if isinstance(node, forbidden_nodes):
            return SQLValidationResult(
                is_safe=False,
                reason=f"Disallowed SQL operation '{type(node).__name__}' detected in query AST.",
                blocked_rule="FORBIDDEN_AST_NODE",
            )

    # Check referenced tables
    referenced_tables = {
        tbl.name.lower() for tbl in tree.find_all(exp.Table) if tbl.name
    }
    for sys_tbl in FORBIDDEN_SYSTEM_TABLES:
        if sys_tbl in referenced_tables:
            return SQLValidationResult(
                is_safe=False,
                reason=f"Access to internal metadata table '{sys_tbl}' is blocked.",
                blocked_rule="SYSTEM_TABLE_BLOCKED",
            )

    # Check PII columns explicitly referenced
    blocked_cols = {c.lower() for c in settings.blocked_columns}
    for col in tree.find_all(exp.Column):
        if col.name and col.name.lower() in blocked_cols:
            return SQLValidationResult(
                is_safe=False,
                reason=(
                    f"Access to sensitive PII column '{col.name}' is blocked by privacy policy. "
                    f"Select non-PII columns instead (e.g., customer_id, full_name, city, segment)."
                ),
                blocked_rule="PII_COLUMN_BLOCKED",
            )

    # Block SELECT * or SELECT c.* when `customers` table is referenced so PII cannot leak
    if "customers" in referenced_tables:
        for star in tree.find_all(exp.Star):
            # Ignore COUNT(*) which lives inside exp.Count
            if isinstance(star.parent, exp.Count):
                continue
            return SQLValidationResult(
                is_safe=False,
                reason=(
                    "Wildcard '*' on 'customers' is blocked because the table contains PII "
                    "(email, phone, password_hash). Explicitly select safe columns such as "
                    "customer_id, full_name, city, state, segment, signup_date."
                ),
                blocked_rule="PII_WILDCARD_BLOCKED",
            )

    # Enforce or clamp LIMIT on top-level query
    existing_limit = tree.args.get("limit")
    if existing_limit is not None and isinstance(existing_limit.expression, exp.Literal):
        try:
            requested_limit = int(existing_limit.expression.this)
            if requested_limit > limit_cap:
                tree.set("limit", exp.Limit(expression=exp.Literal.number(limit_cap)))
        except ValueError:
            tree.set("limit", exp.Limit(expression=exp.Literal.number(limit_cap)))
    elif existing_limit is None:
        tree.set("limit", exp.Limit(expression=exp.Literal.number(limit_cap)))

    sanitized_sql = tree.sql(dialect="sqlite")
    return SQLValidationResult(
        is_safe=True,
        sanitized_sql=sanitized_sql,
        reason="Query passed AST read-only, PII, and row-limit checks.",
    )


def _sqlite_read_only_authorizer(
    action_code: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger_name: str | None,
) -> int:
    """Engine-level SQLite authorizer blocking writes, PRAGMAs, and sqlite_master."""
    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
    if action_code not in allowed_actions:
        return sqlite3.SQLITE_DENY

    if action_code == sqlite3.SQLITE_READ:
        if arg1 and arg1.lower() in FORBIDDEN_SYSTEM_TABLES:
            return sqlite3.SQLITE_DENY
        if arg2 and arg2.lower() in {c.lower() for c in settings.blocked_columns}:
            return sqlite3.SQLITE_DENY

    return sqlite3.SQLITE_OK


class SandboxedSQLiteExecutor:
    """Executes validated read-only SQL against SQLite with timeout and PII output checks."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path or settings.database_path)
        seed_database(self.db_path)

    def _connect_readonly(self) -> sqlite3.Connection:
        uri = f"file:{self.db_path.resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=settings.sql_timeout_seconds)
        conn.row_factory = sqlite3.Row
        conn.set_authorizer(_sqlite_read_only_authorizer)

        start = time.monotonic()

        def _timeout_handler() -> int:
            if (time.monotonic() - start) > settings.sql_timeout_seconds:
                return 1  # Abort query
            return 0

        conn.set_progress_handler(_timeout_handler, 5000)
        return conn

    def list_tables(self) -> list[str]:
        """Return safe user-facing table names (excluding SQLite internal tables)."""
        uri = f"file:{self.db_path.resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
            ).fetchall()
            return [r[0] for r in rows]
        finally:
            conn.close()

    def describe_table(self, table_name: str) -> dict[str, Any]:
        """Return non-sensitive schema metadata and PII redaction notice for a table."""
        safe_tables = set(self.list_tables())
        if table_name not in safe_tables:
            raise SQLGuardrailError(
                f"Unknown table '{table_name}'. Available tables: {sorted(safe_tables)}",
                rule="UNKNOWN_TABLE",
            )

        uri = f"file:{self.db_path.resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            cols = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
            row_count = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
            blocked = {c.lower() for c in settings.blocked_columns}
            schema_cols = []
            for col in cols:
                col_name = col[1]
                is_pii = col_name.lower() in blocked
                schema_cols.append(
                    {
                        "name": col_name,
                        "type": col[2],
                        "primary_key": bool(col[5]),
                        "pii_blocked": is_pii,
                    }
                )
            return {
                "table": table_name,
                "row_count": row_count,
                "columns": schema_cols,
            }
        finally:
            conn.close()

    def execute_readonly(
        self,
        raw_sql: str,
        max_rows: int | None = None,
    ) -> dict[str, Any]:
        """Validate SQL via AST, run in read-only SQLite sandbox, and return structured rows."""
        validation = validate_and_sanitize_sql(raw_sql, max_rows=max_rows)
        if not validation.is_safe:
            raise SQLGuardrailError(validation.reason, validation.blocked_rule)

        conn = self._connect_readonly()
        t0 = time.perf_counter()
        try:
            cur = conn.execute(validation.sanitized_sql)
            fetched = cur.fetchmany(min(max_rows or settings.default_max_rows, settings.hard_max_rows))
            columns = [desc[0] for desc in cur.description] if cur.description else []
            rows = [dict(zip(columns, row)) for row in fetched]
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "sql_executed": validation.sanitized_sql,
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "execution_ms": elapsed_ms,
            }
        except sqlite3.OperationalError as exc:
            msg = str(exc)
            if "interrupted" in msg.lower():
                raise SQLGuardrailError(
                    f"Query exceeded {settings.sql_timeout_seconds}s execution timeout.",
                    rule="QUERY_TIMEOUT",
                ) from exc
            if "not authorized" in msg.lower():
                raise SQLGuardrailError(
                    f"Blocked by SQLite engine authorizer: {msg}",
                    rule="SQLITE_AUTHORIZER_DENIED",
                ) from exc
            raise ValueError(f"SQL execution error: {msg}") from exc
        finally:
            conn.close()
