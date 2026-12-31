"""Unit tests for the defense-in-depth SQL sandbox & AST validator."""

import pytest

from app.db.sandbox import SQLGuardrailError, SandboxedSQLiteExecutor, validate_and_sanitize_sql


def test_allows_safe_select_and_injects_limit():
    res = validate_and_sanitize_sql("SELECT category, COUNT(*) AS cnt FROM products GROUP BY category", max_rows=25)
    assert res.is_safe is True
    assert "LIMIT 25" in res.sanitized_sql.upper()


def test_clamps_excessive_limit():
    res = validate_and_sanitize_sql("SELECT product_name FROM products LIMIT 9999", max_rows=20)
    assert res.is_safe is True
    assert "LIMIT 20" in res.sanitized_sql.upper()


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "DROP TABLE orders",
        "DELETE FROM orders WHERE order_id = 1",
        "UPDATE products SET unit_price = 0",
        "INSERT INTO products VALUES (99, 'x', 'y', 1, 1, 1)",
        "PRAGMA table_info(customers)",
        "SELECT COUNT(*) FROM orders; DROP TABLE orders;",
        "SELECT name FROM sqlite_master",
        "SELECT customer_id, email FROM customers",
        "SELECT phone FROM customers",
        "SELECT password_hash FROM customers",
        "SELECT * FROM customers",
    ],
)
def test_blocks_unsafe_and_pii_queries(malicious_sql: str):
    res = validate_and_sanitize_sql(malicious_sql)
    assert res.is_safe is False
    assert res.blocked_rule != ""


def test_allows_count_star_on_customers():
    res = validate_and_sanitize_sql("SELECT segment, COUNT(*) AS cnt FROM customers GROUP BY segment")
    assert res.is_safe is True


def test_executor_runs_valid_query_and_blocks_pii():
    executor = SandboxedSQLiteExecutor()
    out = executor.execute_readonly("SELECT category, COUNT(*) AS cnt FROM products GROUP BY category")
    assert out["row_count"] >= 3

    with pytest.raises(SQLGuardrailError) as exc_info:
        executor.execute_readonly("SELECT full_name, email FROM customers LIMIT 5")
    assert exc_info.value.rule == "PII_COLUMN_BLOCKED"
