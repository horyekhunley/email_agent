# Email Agent

A stateful **LangGraph** email assistant that inspects, searches, triages, and manages an inbox using local/open-weight LLMs (via Ollama) with **human-in-the-loop (HITL)** approval before mutating email state.

## Features

- **LangGraph `StateGraph` + `MemorySaver`:** Multi-turn tool-calling agent with persistent thread state.
- **Human-in-the-Loop (HITL) Safety:** State-mutating actions (`mark_email_as_read`) pause via LangGraph `interrupt()` and require explicit `[y/N]` confirmation before executing.
- **Structured Triage (`EmailTriageResult`):** Pydantic-validated classification (`category`, `priority`, `summary`, `action_required`, `suggested_reply`).
- **Demo Inbox Mode (`--demo`):** Run and test the full agent loop against a realistic in-memory inbox without IMAP credentials.
- **Automated Test Suite:** Unit and LangGraph integration tests using deterministic fake chat models (`pytest`).

## Architecture

```mermaid
flowchart LR
    U[User CLI] --> G[LangGraph StateGraph]
    G --> L[LLM Node + Bound Tools]
    L -->|Read/Search| T[ToolNode]
    L -->|mark_email_as_read| H{HITL Interrupt}
    H -->|Approved| T
    H -->|Rejected| T
    T --> L
    T --> M[ImapEmailClient / InMemoryEmailClient]
```

## Quickstart

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Try Demo Mode (no IMAP server required)

Ensure [Ollama](https://ollama.com/) is running with your chosen model (default: `qwen3:latest`), then launch:

```bash
python main.py --demo
```

### 3. Connect a real IMAP mailbox

Copy `.env.example` to `.env` and fill in your IMAP credentials:

```bash
cp .env.example .env
python main.py
```

## Run Tests

```bash
pytest -v
```
