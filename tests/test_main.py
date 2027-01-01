"""Tests for the read-only endpoints in app/main.py. No API keys or LLM calls needed."""

from fastapi.testclient import TestClient

from app.agent.pricing import MODEL_OPTIONS
from app.main import app

client = TestClient(app)


def test_health_lists_every_ui_provider():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert set(MODEL_OPTIONS) <= set(body["configured_providers"])


def test_every_ui_model_has_a_price():
    body = client.get("/pricing").json()
    priced = {m["model"] for m in body["models"]}
    for models in body["model_options"].values():
        assert set(models) <= priced


def test_schema_blocks_pii_columns():
    body = client.get("/schema").json()
    assert {"email", "phone", "password_hash"} <= set(body["blocked_pii_columns"])
    assert body["tables"]


def test_mcp_tools_are_listed():
    assert client.get("/mcp/tools").json()["tools"]
