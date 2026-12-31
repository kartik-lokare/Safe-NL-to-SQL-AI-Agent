"""Application configuration using Pydantic Settings."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Central configuration for real LLM providers, cost limits, loop limits, and SQL sandbox."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Safe NL-to-SQL Analytics Agent & MCP Server"
    app_version: str = "2.0.0"

    # Default real LLM provider ("gemini", "openai", "groq", "claude", "ollama")
    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.5-flash"

    gemini_api_key: str = ""
    openai_api_key: str = ""
    groq_api_key: str = ""
    claude_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"

    # Cost & Loop Guardrails
    default_cost_limit_usd: float = 0.02
    hard_max_cost_limit_usd: float = 0.25
    default_max_steps: int = 5
    hard_max_steps: int = 10
    default_max_rows: int = 50
    hard_max_rows: int = 200
    sql_timeout_seconds: float = 2.0

    # Database & Currency Display
    database_path: str = str(BASE_DIR / "data" / "ecommerce.db")
    usd_to_inr_rate: float = 85.0

    # Blocked sensitive columns (PII defense-in-depth)
    blocked_columns: tuple[str, ...] = ("email", "phone", "password_hash")


settings = Settings()
