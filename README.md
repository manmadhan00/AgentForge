# ⚡ AgentForge — Multi-Agent AI Workflow Platform

![CI](https://github.com/manmadhan00/AgentForge/actions/workflows/ci.yml/badge.svg) ![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![License](https://img.shields.io/badge/license-MIT-blue)

![AgentForge dashboard](docs/dashboard.jpg)

AgentForge turns one natural-language request into a team of AI agents that **plan, use tools, check each other and report back**, with every thought, tool call and result streamed live to a web dashboard.

```
User task ──► Planner agent ──► [Researcher | Analyst | Writer] (ReAct loop + tools) ──► Critic agent ──► Final answer
                                     │            │          │
                              search_docs    sql_query   write_report
                              (BM25 RAG)     calculator
```

## Highlights
- **Multi-agent orchestration** — a Planner splits the task into steps and routes each to a specialist; a Critic verifies the step results and writes the final answer.
- **ReAct tool calling** — agents think → call a tool → read the observation → repeat, with a step limit and role-based tool permissions (guardrails).
- **RAG knowledge base** — upload PDF / Markdown / text; documents are chunked and ranked with BM25; answers cite their source.
- **Text-to-SQL analytics** — read-only SQLite access (SELECT only, single statement, read-only connection) over a demo sales database.
- **Safe calculator** — AST-based evaluation, no `eval`.
- **Pluggable LLMs** — `mock` (offline, deterministic), `ollama` (free local models like Qwen 2.5 / Llama 3.1) or any OpenAI-compatible API, behind one interface.
- **Live streaming UI** — Server-Sent Events; plan, thoughts, tool calls, observations and the final answer appear as they happen.
- **Run history & audit trail** — every run and event stored in SQLite and replayable from the sidebar.
- **Tested** — 12 pytest tests (tools, guardrails, agent loop, API streaming).

## Run it (Windows)
1. Install Python 3.10+ (tick *Add to PATH*).
2. Double-click **`run.bat`** — it creates a virtual environment, installs packages and opens http://127.0.0.1:8000.

Linux / macOS: `./run.sh` · Docker with a local LLM included: `docker compose up` (then `docker compose exec ollama ollama pull qwen2.5:7b`)

## Use a real LLM (free, local)
1. Install Ollama from ollama.com, then run `ollama pull qwen2.5:7b`.
2. In `.env` set `LLM_PROVIDER=ollama` (or pick *Ollama* in the sidebar).

For a hosted model set `LLM_PROVIDER=openai`, `OPENAI_API_KEY` and `OPENAI_MODEL` (works with OpenAI, Groq, Together, LM Studio…).

## Try these tasks
- *Which city brings the most revenue, and what is 18% GST on 125000? Save a report.*
- *What is the leave policy for employees?*
- *Top 5 customers by revenue* · *Show the monthly sales trend*

## Project structure
```
app/
  main.py        FastAPI: /api/run (SSE), /api/runs, /api/docs, /api/tools, /api/reports
  agents.py      Planner, ReAct executor, Critic, role guardrails
  llm.py         Ollama / OpenAI-compatible / Mock providers + robust JSON parsing
  memory.py      SQLite run history and event log
  tools/         calculator, search_docs (BM25 RAG), sql_query, describe_database, write_report, current_datetime
  static/        single-page dashboard (vanilla JS, no build step)
data/docs/       knowledge-base documents (sample handbook + FAQ)
tests/           pytest suite
```

## Evaluation
`python -m eval.run_eval` runs 10 benchmark tasks (documents, SQL analytics, maths, multi-step) and reports tool-selection accuracy, answer accuracy and latency. Run it with `--provider ollama` to benchmark your local model against the offline baseline.

| Brain | Tool selection | Answer accuracy |
|---|---|---|
| Offline mock (deterministic baseline) | 10/10 | 10/10 |
| Your local LLM | run `python -m eval.run_eval --provider ollama` | |

## Tests
`python -m pytest -q` (also runs on every push via GitHub Actions)

## Tech
Python · FastAPI · Pydantic · SQLite · Server-Sent Events · BM25 · Ollama / OpenAI API · JavaScript · pytest · Docker
