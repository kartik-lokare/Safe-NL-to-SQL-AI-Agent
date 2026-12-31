# Safe NL-to-SQL AI Agent & MCP Server

A real **Generative AI Analytics Agent** built with **FastAPI**, **Streamlit**, **`sqlglot`**, **Pydantic**, and the **Model Context Protocol (MCP)** SDK.

Supports real API keys from **Google Gemini** (`gemini-2.5-flash`, `gemini-2.5-pro`), **OpenAI** (`gpt-4o-mini`, `gpt-4o`), **Groq** (`llama-3.3-70b-versatile`), and **Anthropic Claude**, or local **Ollama** (`ollama-local`), protected by a **4-layer SQL sandbox**, **PII redaction**, and **Cost Limit & Loop Limit circuit breakers**.

---

## Quickstart (Local — Windows / Mac / Linux)

```bash
cd safe-sql-agent
python -m venv .venv
# Linux/Mac: source .venv/bin/activate
# Windows:   .venv\Scripts\activate
pip install -r requirements.txt

# Launch FastAPI (:8000) + Streamlit (:8501)
python run.py
```

### Connecting Your Real LLM API Key (`.env`)
Open the `.env` file in this folder and paste your real key(s):
```env
GEMINI_API_KEY=your_gemini_key
OPENAI_API_KEY=your_openai_key
GROQ_API_KEY=your_groq_key
CLAUDE_API_KEY=your_claude_key
```
Or run **Ollama** locally (`http://localhost:11434/v1`) with zero API cost.

---

## Tests & Evaluation

```bash
# Run 25 unit & integration tests
python -m pytest -v

# Run 18-case benchmark (add --live --provider gemini --api-key YOUR_KEY for live LLM eval)
python evals/run_eval.py
```

---

## Cloud / Docker Deployment

Deploy directly with `Dockerfile` or `docker-compose.yml`:

```bash
# Single container
docker build -t safe-sql-agent .
docker run -p 8501:8501 -e GEMINI_API_KEY=your_key safe-sql-agent

# Multi-container (FastAPI :8000 + Streamlit :8501)
docker compose up --build
```

---

## Included Study PDFs (For Freshers & Interviews)
1. **`Safe_NL_to_SQL_Agent_Interview_Guide.pdf`** — Architecture, Cost Limit & Loop Limit math, what increases/decreases cost, SQL sandbox, and Top 15 interview Q&As.
2. **`Safe_NL_to_SQL_UI_Buttons_Guide.pdf`** — Walkthrough of every sidebar control, button, tab, and metric in the clean Streamlit UI.
