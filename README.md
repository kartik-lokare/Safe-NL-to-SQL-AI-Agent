<div align="center">

# 🛡️ Safe NL-to-SQL AI Agent & MCP Server

### Ask business questions in plain English, with SQL guardrails, PII protection and cost limits

[![CI](https://github.com/kartik-lokare/Safe-NL-to-SQL-AI-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/kartik-lokare/Safe-NL-to-SQL-AI-Agent/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://safe-nl-to-sql-ai-agent.onrender.com/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

**[🚀 Try the Live App](https://safe-nl-to-sql-ai-agent.onrender.com/)**

</div>

---

## 📌 Overview

This AI analytics agent turns a plain-English question into a **read-only SQL query**, runs it on a sample e-commerce database, and returns an answer with a table, a chart and a step-by-step trace.

LLM-generated SQL is never trusted directly. Every query is parsed, checked and sandboxed before it runs, and every agent run has a **cost limit** and a **loop limit**.

> ⏳ **Note:** On Render's free tier, the first request after a period of inactivity can take about a minute.

---

## ✨ Features

- 💬 Natural-language questions answered by a multi-step, tool-using agent
- 🤖 Choice of **Google Gemini**, **OpenAI** or **Groq** models
- 🔁 **Self-correction** when a generated query raises a SQL error
- 🛡️ Blocks writes, stacked queries, system tables and **PII columns**
- 💰 **Cost Limit** and **Loop Limit** circuit breakers
- 📊 Result tables, charts and a per-step cost and token trace
- 🧮 **Cost Limit Explorer** to compare optimized and unoptimized cost
- 🧩 **MCP server** exposing the read-only database tools
- 🧪 Automated tests and a GitHub Actions pipeline

---

## 🏗️ Architecture

```mermaid
flowchart LR
    U([👤 User]) --> F[Streamlit UI]
    F -->|POST /query| B[FastAPI Backend]
    B --> A[Agent Orchestrator<br/>cost and loop limits]
    A <--> L[LLM API]
    A --> G[SQL Guardrails<br/>sqlglot AST]
    G --> D[(SQLite<br/>read-only)]
    M[MCP Client] --> S[MCP Server] --> G
```

---

## 🧠 How the Agent Works

1. Before each step, the agent checks the remaining budget and step count
2. The LLM returns one JSON action: `list_tables`, `describe_table`, `run_readonly_sql` or `final_answer`
3. SQL is validated, then executed in the sandbox
4. SQL errors go back to the LLM so it can fix the query
5. A guardrail violation in a query stops the run immediately

### 🔐 SQL Safety Layers

| Layer | Protection |
| --- | --- |
| **AST validation** | Single read-only statement only; no writes, DDL or `PRAGMA` |
| **PII policy** | Blocks `email`, `phone`, `password_hash` and `SELECT *` on `customers` |
| **SQLite sandbox** | Read-only connection, engine authorizer and 2-second timeout |
| **Row limits** | `LIMIT` is added or capped automatically |

### 🗄️ Sample Database

Synthetic data in five tables: `customers`, `products`, `orders`, `order_items` and `support_tickets`.

---

## 🛠️ Tech Stack

| Category | Tools |
| --- | --- |
| **Language** | Python 3.12 |
| **Backend** | FastAPI, Uvicorn, Pydantic |
| **Frontend** | Streamlit, Pandas, Plotly |
| **SQL safety** | sqlglot, SQLite |
| **Agent tools** | MCP SDK, tiktoken |
| **Testing / DevOps** | pytest, Docker, Docker Compose, GitHub Actions |
| **Cloud** | Render |

---

## 📂 Project Structure

```
Safe-NL-to-SQL-AI-Agent/
├── app/
│   ├── main.py               # FastAPI application
│   ├── mcp_server.py         # MCP server
│   ├── config.py             # Settings and limits
│   ├── schemas.py            # Pydantic models
│   ├── agent/                # Orchestrator, LLM client, pricing
│   └── db/                   # Database seeder and SQL sandbox
├── frontend/streamlit_app.py # Streamlit UI
├── tests/                    # pytest suite
├── evals/                    # 18-case benchmark
├── .github/workflows/ci.yml  # CI pipeline
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── run.py                    # Starts backend and frontend
```

---

## 🚀 Getting Started

```bash
git clone https://github.com/kartik-lokare/Safe-NL-to-SQL-AI-Agent.git
cd Safe-NL-to-SQL-AI-Agent
```

Create a `.env` file with at least one key. Never commit this file.

```env
GEMINI_API_KEY=your_key
OPENAI_API_KEY=your_key
GROQ_API_KEY=your_key
```

### Option 1: Docker Compose

```bash
docker compose up --build
```

### Option 2: Run without Docker

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

| Service | URL |
| --- | --- |
| Streamlit app | http://localhost:8501 |
| API | http://localhost:8000 |
| API docs | http://localhost:8000/docs |

### Example Questions

- What is the total revenue and units sold by product category?
- Show monthly completed order revenue trend.
- Which top 10 customers have the highest lifetime spend?

---

## 🔌 API Reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status and configured providers |
| `GET` | `/schema` | Tables, columns and blocked PII columns |
| `GET` | `/pricing` | UI models and price estimates |
| `GET` | `/mcp/tools` | MCP tool list |
| `GET` | `/sample-queries` | Example and adversarial questions |
| `GET` | `/evals/latest` | Latest benchmark report |
| `POST` | `/query` | Run the agent |
| `POST` | `/validate-sql` | Check SQL against the guardrails |
| `POST` | `/budget-simulator` | Estimate agent cost |

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Total revenue by category", "provider": "gemini", "model": "gemini-3.5-flash-lite"}'
```

---

## 🧪 Testing & CI/CD

```bash
python -m pytest -q
python evals/run_eval.py   # offline benchmark, no API key needed
```

Every push and pull request to `main` runs the tests and then builds the Docker image. With Render's **Auto-Deploy** set to *After CI Checks Pass*, only passing commits are deployed.

The offline benchmark passes **18/18 cases**. It uses mocked LLM responses, so it checks the agent logic and guardrails, not how accurate a real model is.

---

## ☁️ Deployment (Render)

1. Create a **Web Service** from this repository and choose **Docker**
2. Add your API keys under **Environment**
3. Set **Auto-Deploy** to **After CI Checks Pass**

One container runs both services through `run.py`.

---

## ⚠️ Limitations

- The data is synthetic and for demonstration only
- Costs are estimates; check your provider's current pricing
- The app has no user login, so public visitors use your API quota

---

## 🔮 Future Improvements

- [ ] Add user authentication and rate limiting
- [ ] Support PostgreSQL and MySQL
- [ ] Run a live benchmark with real models
- [ ] Add conversation memory for follow-up questions

---

## 👤 Author

**Kartik Lokare**

- 💼 LinkedIn: [linkedin.com/in/kartik-lokare](https://www.linkedin.com/in/kartik-lokare)
- 🐙 GitHub: [@kartik-lokare](https://github.com/kartik-lokare)
- 📧 Email: kartiklokare8@gmail.com
