# Credit Cards Agent

A Pydantic AI agent that acts as a personal credit card assistant. Routes questions to the right tool — card policy questions go to the RAG pipeline, personal account questions go to the credit cards backend, and questions needing both get both.

---

## Architecture

```
User question
     │
     ▼
Pydantic AI Agent (gpt-4o-mini)
     │
     ├── query_card_benefits_rag   ← card terms, coverage limits, lounge access,
     │         │                      trip insurance, policies (PDF knowledge base)
     │         ▼
     │   CC Benefits RAG Service
     │
     ├── get_benefit_status        ← personal benefit usage, remaining balances,
     │                                expiring benefits
     ├── get_cards                 ← cards owned, annual fees, multipliers
     └── get_wallet_status         ← currency wallet balances, year-end pace
               │
               ▼
         CC Backend API (/agent/*)
```

**Distributed tracing:** When the agent calls the RAG service, it passes Langfuse trace context via HTTP headers so both spans appear nested under a single trace in Langfuse.

---

## Services

| Service | Purpose |
|---|---|
| **CC Benefits RAG** | Vector + BM25 hybrid retrieval over card benefits PDFs |
| **CC Backend** | Personal account data — benefits, cards, wallets |
| **Langfuse** | Trace explorer — agent runs with nested tool-call spans |

---

## Project Structure

```
credit-cards-agent/
├── agent.py        ← Pydantic AI agent + tool definitions (4 tools)
├── service.py      ← FastAPI service — /chat/stream (SSE) + /chat (fallback)
├── config.py       ← Settings from environment variables
├── logger.py       ← structlog setup — pretty locally, JSON on Railway
├── requirements.txt
├── railway.json    ← Railway start command
└── .env.example
```

---

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in API keys
```

### Environment Variables

```
OPENAI_API_KEY=
RAG_SERVICE_URL=http://localhost:8001        # or Railway URL in prod
CC_API_URL=http://localhost:8000             # or Railway URL in prod
LANGFUSE_PUBLIC_KEY=                         # optional — enables tracing
LANGFUSE_SECRET_KEY=
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

---

## Running Locally

```bash
uvicorn service:app --port 8002 --reload
```

Requires the CC Benefits RAG service (`:8001`) and CC Backend (`:8000`) to be running. Use the root `Makefile` to start everything at once:

```bash
# From credit_cards/ repo root
make dev    # starts all 4 services
make stop   # kills all ports
```

---

## API

### `POST /chat/stream` — SSE streaming (default)

Streams the final LLM answer token-by-token. Tool calls execute silently first, then the answer streams.

```bash
curl -N -X POST http://localhost:8002/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "What benefits are expiring soon?", "owner_id": "<uuid>"}'
```

**Event format:**
```
data: {"chunk": "You have"}
data: {"chunk": " 2 benefits"}
...
data: [DONE]
```

### `POST /chat` — non-streaming fallback

```bash
curl -X POST http://localhost:8002/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Does Amex Platinum have lounge access?", "owner_id": "<uuid>"}'
```

**Response:**
```json
{"response": "Yes, the Amex Platinum includes access to..."}
```

### `GET /health`

```json
{"status": "ok"}
```

---

## Routing Logic

The agent routes based on the system prompt:

| Question type | Tool called |
|---|---|
| Card terms, coverage limits, lounge access, policies | `query_card_benefits_rag` |
| Personal benefit usage, remaining balances, expiring | `get_benefit_status` |
| Cards owned, annual fees, point multipliers | `get_cards` |
| Currency wallet balances, year-end pace | `get_wallet_status` |
| Needs both policy + personal data | Both tools |

---

## Observability

Traces appear in [Langfuse](https://cloud.langfuse.com) as `agent-run` spans with:
- Root span: full user message → final response
- Nested RAG span: retrieval pipeline (embeddings, reranker scores, detected cards)

Logs use [structlog](https://www.structlog.org) — coloured output locally, JSON on Railway. Each log line includes `trace_id` for correlation with Langfuse.

For deployed services, configure a Railway log drain to ship stdout JSON to your log aggregator.

---

## Deployment (Railway)

Start command (set in `railway.json`):
```
uvicorn service:app --host 0.0.0.0 --port $PORT
```

Set these env vars in Railway (override the localhost defaults):
```
RAG_SERVICE_URL=https://credit-cards-rag-production.up.railway.app
CC_API_URL=https://selfless-luck-production.up.railway.app
```
