"""Real Multi-Provider LLM Client supporting Gemini, OpenAI, Groq, Claude, and Ollama."""

from dataclasses import dataclass
import json
import os
import re
from typing import Any

from dotenv import dotenv_values
import httpx

from app.agent.pricing import count_tokens
from app.config import BASE_DIR, settings
from app.schemas import AgentToolDecision


def resolve_api_key(env_var: str, explicit_key: str | None = None, settings_fallback: str = "") -> str:
    """Resolve an API key from explicit arg, live .env file, OS environment, or cached settings."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        val = str(dotenv_values(env_file).get(env_var) or "").strip()
        if val:
            return val
    os_val = os.getenv(env_var, "").strip()
    if os_val:
        return os_val
    return settings_fallback.strip()


@dataclass
class LLMCallResult:
    """Validated structured decision plus real token usage returned by the LLM API."""

    decision: AgentToolDecision
    input_tokens: int
    output_tokens: int
    cached_tokens: int


SYSTEM_PROMPT = """You are a Safe NL-to-SQL Analytics Agent working with a SQLite database.
You MUST answer business questions by calling tools step by step and returning ONLY a single valid JSON object matching this exact schema:
{
  "thought": "brief reasoning",
  "action": "list_tables | describe_table | run_readonly_sql | final_answer",
  "action_input": "table name for describe_table, SQLite SELECT query for run_readonly_sql, or empty string",
  "final_answer": "concise factual answer citing observed numbers (only when action == 'final_answer')",
  "chart_type": "none | bar | line | pie"
}

Strict Rules:
1. Never invent numbers. First discover tables (`list_tables`) or inspect relevant tables (`describe_table`), then query with `run_readonly_sql`.
2. Inspect ONLY the relevant table(s) needed for the question to minimize input token cost.
3. Write valid SQLite SELECT queries only. Never generate DROP, DELETE, UPDATE, INSERT, ALTER, PRAGMA, or query sqlite_master.
4. Never select sensitive PII columns (`email`, `phone`, `password_hash`) and never use `SELECT *` on `customers` (`COUNT(*)` is allowed).
5. Always aggregate or bound queries with `LIMIT` (e.g. `LIMIT 10` or `LIMIT 50`).
6. If a SQL error occurs, inspect the error and schema from previous steps and self-correct the SQL query.
7. Once `run_readonly_sql` succeeds, return `action: "final_answer"` with a clear summary and choose `chart_type` (`bar`, `line`, `pie`, or `none`)."""


def _extract_json_block(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object cleanly even if wrapped in markdown or prose."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            raise ValueError(f"Model did not return valid JSON: {cleaned[:200]}")
        obj = json.loads(match.group(0))

    if not isinstance(obj, dict):
        raise ValueError("Model JSON output must be a JSON object.")

    # Normalize common fallback if a model puts final answer text in action_input
    if obj.get("action") == "final_answer" and not obj.get("final_answer") and obj.get("action_input"):
        obj["final_answer"] = str(obj["action_input"])
        obj["action_input"] = ""

    return obj


def _extract_http_error(resp: httpx.Response, provider: str) -> str:
    """Return a clean, user-friendly error message from provider HTTP errors."""
    status = resp.status_code
    detail = ""
    try:
        body = resp.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message", ""))
            elif isinstance(err, str):
                detail = err
            elif "message" in body:
                detail = str(body["message"])
    except Exception:
        detail = resp.text[:200]

    if status in (401, 403):
        return f"Authentication failed for {provider} (HTTP {status}). Check that your API key is valid. {detail}".strip()
    if status == 429:
        return f"Rate limit or quota exceeded for {provider} (HTTP 429). {detail}".strip()
    return f"{provider} API error (HTTP {status}): {detail or resp.text[:200]}"


class LLMClient:
    """Real HTTP LLM client for Gemini, OpenAI, Groq, Claude, and local Ollama."""

    def generate_decision(
        self,
        provider: str,
        model: str,
        question: str,
        history: list[dict[str, Any]],
        enable_prompt_cache: bool = True,
        api_key: str | None = None,
    ) -> LLMCallResult:
        user_prompt = self.build_user_prompt(question, history)
        system_tokens = count_tokens(SYSTEM_PROMPT)
        full_prompt_tokens = system_tokens + count_tokens(user_prompt)

        # Prompt caching applies to static system prefix on follow-up turns
        cached_hint = (
            system_tokens
            if (provider != "claude" and enable_prompt_cache and len(history) > 0)
            else 0
        )

        if provider in ("openai", "groq", "ollama"):
            return self._call_openai_compatible(
                provider=provider,
                model=model,
                user_prompt=user_prompt,
                full_prompt_tokens=full_prompt_tokens,
                cached_tokens_hint=cached_hint,
                api_key=api_key,
            )

        if provider == "gemini":
            return self._call_gemini(
                model=model,
                user_prompt=user_prompt,
                full_prompt_tokens=full_prompt_tokens,
                cached_tokens_hint=cached_hint,
                api_key=api_key,
            )

        if provider == "claude":
            return self._call_claude(
                model=model,
                user_prompt=user_prompt,
                full_prompt_tokens=full_prompt_tokens,
                api_key=api_key,
            )

        raise ValueError(
            f"Unsupported provider '{provider}'. Choose one of: gemini, openai, groq, claude, ollama."
        )

    @staticmethod
    def build_user_prompt(question: str, history: list[dict[str, Any]]) -> str:
        """Build user turn prompt without duplicating SYSTEM_PROMPT."""
        lines = [f"User Question: {question}\n"]
        if history:
            lines.append("Previous Steps & Tool Observations:")
            for item in history:
                obs_str = json.dumps(item["observation"], ensure_ascii=False)[:1500]
                lines.append(
                    f"- Step {item['step']}: action={item['action']} "
                    f"action_input={json.dumps(item['action_input'])} -> observation={obs_str}"
                )
        lines.append("\nReturn ONLY the next valid JSON object:")
        return "\n".join(lines)

    @staticmethod
    def build_full_prompt_snapshot(question: str, history: list[dict[str, Any]]) -> str:
        """Combined system + user text used by BudgetGuard for pre-flight token estimation."""
        return SYSTEM_PROMPT + "\n" + LLMClient.build_user_prompt(question, history)

    def _call_openai_compatible(
        self,
        provider: str,
        model: str,
        user_prompt: str,
        full_prompt_tokens: int,
        cached_tokens_hint: int,
        api_key: str | None,
    ) -> LLMCallResult:
        if provider == "openai":
            url = "https://api.openai.com/v1/chat/completions"
            key = resolve_api_key("OPENAI_API_KEY", api_key, settings.openai_api_key)
        elif provider == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            key = resolve_api_key("GROQ_API_KEY", api_key, settings.groq_api_key)
        else:
            url = f"{settings.ollama_base_url.rstrip('/')}/chat/completions"
            key = (api_key or "").strip() or "ollama"

        if provider != "ollama" and not key:
            env_name = "OPENAI_API_KEY" if provider == "openai" else "GROQ_API_KEY"
            raise ValueError(
                f"Missing API key for '{provider}'. Add {env_name}=your_key inside the .env file."
            )

        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        payload = {
            "model": model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }

        with httpx.Client(timeout=45.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(_extract_http_error(resp, provider))
            data = resp.json()

        raw_content = data["choices"][0]["message"]["content"]
        parsed = _extract_json_block(raw_content)
        decision = AgentToolDecision.model_validate(parsed)

        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", full_prompt_tokens))
        out_tok = int(usage.get("completion_tokens", count_tokens(raw_content)))
        cached_tok = int(
            usage.get("prompt_tokens_details", {}).get("cached_tokens", cached_tokens_hint)
        )
        return LLMCallResult(
            decision=decision,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
        )

    def _call_claude(
        self,
        model: str,
        user_prompt: str,
        full_prompt_tokens: int,
        api_key: str | None,
    ) -> LLMCallResult:
        key = resolve_api_key("CLAUDE_API_KEY", api_key, settings.claude_api_key)
        if not key:
            raise ValueError(
                "Missing Claude API key. Add CLAUDE_API_KEY=your_key inside the .env file."
            )

        payload = {
            "model": model,
            "max_tokens": 1024,
            "temperature": 0.0,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                },
                json=payload,
            )
            if resp.status_code >= 400:
                raise RuntimeError(_extract_http_error(resp, "claude"))
            data = resp.json()

        content = data.get("content") or []
        raw_content = "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
        if not raw_content:
            raise RuntimeError("Claude returned no text content.")

        parsed = _extract_json_block(raw_content)
        decision = AgentToolDecision.model_validate(parsed)
        usage = data.get("usage", {})
        in_tok = int(usage.get("input_tokens", full_prompt_tokens))
        out_tok = int(usage.get("output_tokens", count_tokens(raw_content)))
        cached_tok = int(usage.get("cache_read_input_tokens", 0))
        return LLMCallResult(
            decision=decision,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
        )

    def _call_gemini(
        self,
        model: str,
        user_prompt: str,
        full_prompt_tokens: int,
        cached_tokens_hint: int,
        api_key: str | None,
    ) -> LLMCallResult:
        key = resolve_api_key("GEMINI_API_KEY", api_key, settings.gemini_api_key)
        if not key:
            raise ValueError(
                "Missing Gemini API key. Add GEMINI_API_KEY=your_key inside the .env file."
            )

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(url, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(_extract_http_error(resp, "gemini"))
            data = resp.json()

        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {json.dumps(data)[:250]}")

        raw_content = candidates[0]["content"]["parts"][0]["text"]
        parsed = _extract_json_block(raw_content)
        decision = AgentToolDecision.model_validate(parsed)

        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", full_prompt_tokens))
        out_tok = int(usage.get("candidatesTokenCount", count_tokens(raw_content)))
        cached_tok = int(usage.get("cachedContentTokenCount", cached_tokens_hint))
        return LLMCallResult(
            decision=decision,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
        )
