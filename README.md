# Document RAG + Interview Booking API

A production-style **FastAPI** backend that does three things:

1. **Document ingestion** — upload PDF/TXT files, extract the text, split it with a
   selectable chunking strategy, embed the chunks and index them in **Qdrant**
   (metadata is stored in **SQLite**).
2. **Conversational RAG** — ask questions that are answered **only** from the
   ingested documents, with multi-turn memory kept in **Redis**. The retrieval
   pipeline is implemented **manually** (no `RetrievalQAChain`).
3. **Interview booking** — book an interview either with a structured request or
   through a **natural-language conversation** in which the assistant collects the
   name, email, date and time, asks follow-up questions for missing data and
   refuses to save incomplete or duplicate bookings.

There is **no frontend** — everything is exercised through the REST API and the
auto-generated Swagger UI.

---

## Table of contents

- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Technology stack](#technology-stack)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
  - [LLM API](#llm-api)
  - [Qdrant](#qdrant)
  - [Redis](#redis)
- [Running the API](#running-the-api)
- [API reference](#api-reference)
  - [Health](#health)
  - [Documents](#documents)
  - [Chat (RAG)](#chat-rag)
  - [Bookings](#bookings)
- [How it works](#how-it-works)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)

---

## Architecture

```
              ┌──────────────────────────────────────────────────────────┐
              │                        FastAPI app                        │
              │                     (app/main.py)                         │
              │                                                            │
  Client ───► │  Routes          Services                    Infra         │
              │  ───────         ────────                    ─────         │
              │  /documents  ──► IngestionService ──┬─────► Qdrant (vectors)
              │                                     └─────► SQLite (metadata)
              │  /chat       ──► RAGService ────────┬─────► Qdrant (search)
              │                                     ├─────► Redis (memory)
              │                                     └─────► LLM API (answer)
              │  /bookings   ──► BookingService ────┬─────► SQLite (bookings)
              │                                     ├─────► Redis (draft state)
              │                                     └─────► LLM API (phrasing)
              └──────────────────────────────────────────────────────────┘
```

Key design decisions:

- **Manual RAG pipeline.** The query is embedded, a similarity search is run
  against Qdrant, the retrieved chunks are formatted into a grounded prompt and
  sent to the LLM. Nothing is hidden behind a framework chain.
- **Deterministic booking understanding + LLM phrasing.** Field extraction,
  validation and deduplication are deterministic Python, so the booking flow
  never depends on an LLM "hallucinating" a field. The LLM is only used to phrase
  the reply; if the LLM is not configured a template reply is used instead and the
  flow still completes.
- **Service singletons on `app.state`.** Built once during the lifespan startup
  and fetched by thin route dependencies, which makes them trivially
  swappable in tests.
- **Grounded answers.** When no chunk passes the similarity threshold the model is
  instructed to say it does not know rather than inventing an answer
  (`used_context: false`).

---

## Project structure

```
RAG/
├── app/
│   ├── __init__.py
│   ├── main.py                     # App factory, lifespan, router wiring
│   ├── core/                       # Cross-cutting configuration
│   │   ├── config.py               # Pydantic-settings Settings + get_settings()
│   │   ├── exceptions.py           # AppError hierarchy + exception handlers
│   │   └── logging.py              # Logging configuration
│   ├── db/                         # Database layer
│   │   ├── database.py             # Engine, SessionLocal, Base, get_db(), init_db()
│   │   └── models.py               # Document, Chunk, Booking ORM models
│   ├── schemas/                    # Pydantic request/response models
│   │   ├── common.py
│   │   ├── document.py
│   │   ├── chat.py
│   │   └── booking.py
│   ├── services/                   # Business logic
│   │   ├── document_loader.py      # PDF/TXT text extraction
│   │   ├── chunking.py             # fixed-size + recursive chunkers
│   │   ├── embedding.py            # Embedder abstraction (Sentence Transformers)
│   │   ├── vector_store.py         # Qdrant wrapper
│   │   ├── memory.py               # Redis conversation memory
│   │   ├── llm.py                  # OpenAI-compatible chat client
│   │   ├── ingestion.py            # Orchestrates the ingestion pipeline
│   │   ├── rag.py                  # Manual RAG pipeline
│   │   └── booking.py              # Conversational booking logic
│   └── api/
│       ├── deps.py                 # Dependency providers (services from app.state)
│       └── routes/
│           ├── health.py
│           ├── ingestion.py        # /documents
│           ├── chat.py             # /chat
│           └── booking.py          # /bookings
├── tests/
│   ├── conftest.py                 # Test doubles (fake embedder/LLM/Redis) + fixtures
│   ├── test_chunking.py
│   ├── test_ingestion.py
│   ├── test_chat.py
│   └── test_booking.py
├── .env.example                    # Template for environment variables
├── .gitignore
├── requirements.txt                # Runtime dependencies
├── requirements-dev.txt            # + pytest / fakeredis
├── pytest.ini
└── README.md
```

---

## Technology stack

| Concern            | Choice                                                     |
| ------------------ | ---------------------------------------------------------- |
| Web framework      | FastAPI + Uvicorn                                          |
| Validation         | Pydantic v2 + pydantic-settings                            |
| Vector database    | **Qdrant** (`qdrant-client`)                               |
| Conversation memory| **Redis** (`redis-py`)                                     |
| Metadata / bookings| **SQLite** via SQLAlchemy 2.0                              |
| Embeddings         | Sentence Transformers (`all-MiniLM-L6-v2` by default)      |
| LLM                | Any OpenAI-compatible `/chat/completions` API (env-configured) |
| PDF parsing        | `pypdf`                                                    |
| HTTP client        | `httpx`                                                    |

> FAISS, Chroma and `RetrievalQAChain` are intentionally **not** used.

---

## Prerequisites

- **Python 3.10+** (developed and verified on Python 3.13).
- A **Qdrant** instance or the server-less/in-memory mode (see below).
- A **Redis** instance (or `fakeredis` for tests).
- An **LLM API key** (OpenAI or any OpenAI-compatible provider).

The easiest way to run Qdrant and Redis locally is Docker:

```bash
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant
docker run -d --name redis  -p 6379:6379 redis:7-alpine
```

---

## Installation

```bash
# 1. Clone/copy the project and enter it
cd RAG

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create your environment file and fill it in
copy .env.example .env        # Windows
# cp .env.example .env        # macOS / Linux
```

> The first run downloads the Sentence Transformers model (a few hundred MB for
> `all-MiniLM-L6-v2`). It is cached under `~/.cache/huggingface`.

---

## Configuration

All configuration is read from environment variables (optionally via a local
`.env` file). **No secret is ever hard-coded.** Copy [.env.example](file:///c:/Users/main/Desktop/RAG/.env.example)
to `.env` and adjust the values.

### LLM API

The client speaks the OpenAI **chat completions** protocol, so it works with
OpenAI, Azure OpenAI-compatible gateways, Groq, Together, Ollama, vLLM, etc.

```dotenv
OPENAI_API_KEY=sk-...                       # required for real answers
OPENAI_BASE_URL=https://api.openai.com/v1   # point elsewhere for other providers
LLM_MODEL=gpt-4o-mini
LLM_TEMPERATURE=0.1
LLM_MAX_TOKENS=800
```

If `OPENAI_API_KEY` is empty, the app still boots, `/health` reports
`"llm": false`, and `/chat` returns a clear `502` explaining that the LLM is not
configured (it does **not** fake an answer).

### Qdrant

Three ways to connect (resolution order shown):

```dotenv
# Option A — a running Qdrant server (default)
QDRANT_HOST=localhost
QDRANT_PORT=6333

# Option B — a remote / managed cluster
# QDRANT_URL=https://your-cluster.qdrant.io
# QDRANT_API_KEY=your-qdrant-api-key

# Option C — server-less local modes (great for dev / tests)
# QDRANT_USE_MEMORY=true      # in-memory, wiped on exit
# QDRANT_PATH=./data/qdrant   # on-disk, persisted locally

QDRANT_COLLECTION=documents
```

> **Important:** `EMBEDDING_DIM` must match the output dimensionality of
> `EMBEDDING_MODEL` (`all-MiniLM-L6-v2` → `384`, `bge-base-en-v1.5` → `768`).
> The vector store validates this on the first upsert and raises a clear error on
> a mismatch.

### Redis

Used for chat memory and booking draft state.

```dotenv
REDIS_URL=redis://localhost:6379/0
REDIS_KEY_PREFIX=rag
CONVERSATION_TTL_SECONDS=86400   # chat history expires after 24h
MAX_HISTORY_MESSAGES=20          # recent turns kept per session
```

### Other useful settings

```dotenv
DATABASE_URL=sqlite:///./data/app.db
TOP_K=4                  # chunks retrieved per question
SCORE_THRESHOLD=0.2      # min cosine similarity to count as relevant
DEFAULT_CHUNK_STRATEGY=recursive   # or "fixed"
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
MAX_UPLOAD_SIZE_MB=20
BOOKING_OPEN_HOUR=9
BOOKING_CLOSE_HOUR=18
```

---

## Running the API

```bash
uvicorn app.main:app --reload
```

- Swagger UI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>
- OpenAPI schema: <http://127.0.0.1:8000/openapi.json>

All business endpoints live under the `/api/v1` prefix.

---

## API reference

### Health

| Method | Path      | Description                              |
| ------ | --------- | ---------------------------------------- |
| GET    | `/`       | Service banner                           |
| GET    | `/health` | Status of Qdrant, Redis, LLM, embeddings |

`GET /health` never raises — each dependency is probed independently:

```json
{
  "status": "ok",
  "checks": { "qdrant": true, "redis": true, "llm": true, "embeddings": true }
}
```

### Documents

#### `POST /api/v1/documents` — upload & index

`multipart/form-data`:

| Field           | Type    | Notes                                                |
| --------------- | ------- | ---------------------------------------------------- |
| `file`          | file    | `.pdf`, `.txt` or `.md`                              |
| `strategy`      | string  | `fixed` or `recursive` (defaults to config)          |
| `chunk_size`    | int     | 50–8000 characters                                   |
| `chunk_overlap` | int     | 0–4000; must be `< chunk_size`                       |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/documents \
  -F "file=@handbook.pdf" \
  -F "strategy=recursive" \
  -F "chunk_size=1000" \
  -F "chunk_overlap=150"
```

`201 Created`:

```json
{
  "document_id": "b6f0c9a2-1f5e-4a9c-8d2b-2a1f4c7e9d10",
  "filename": "handbook.pdf",
  "content_type": "application/pdf",
  "size_bytes": 182734,
  "chunk_strategy": "recursive",
  "chunk_count": 42,
  "character_count": 38721,
  "status": "processed"
}
```

Other document endpoints:

| Method | Path                        | Description                          |
| ------ | --------------------------- | ------------------------------------ |
| GET    | `/api/v1/documents`         | List documents (newest first)        |
| GET    | `/api/v1/documents/{id}`    | A document with its chunks           |
| DELETE | `/api/v1/documents/{id}`    | Delete a document and its vectors    |

### Chat (RAG)

#### `POST /api/v1/chat` — ask a question

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"user-42","message":"What is the leave policy?","top_k":4}'
```

`200 OK`:

```json
{
  "session_id": "user-42",
  "answer": "Employees accrue 1.5 days of leave per month...",
  "used_context": true,
  "sources": [
    {
      "document_id": "b6f0c9a2-1f5e-4a9c-8d2b-2a1f4c7e9d10",
      "filename": "handbook.pdf",
      "chunk_index": 12,
      "score": 0.78,
      "snippet": "Employees accrue 1.5 days of paid leave per month..."
    }
  ]
}
```

When nothing relevant is found, the answer explicitly states that the documents do
not contain the information and `used_context` is `false`.

| Method | Path                             | Description                          |
| ------ | -------------------------------- | ------------------------------------ |
| POST   | `/api/v1/chat`                   | One RAG turn (multi-turn via session)|
| POST   | `/api/v1/chat/retrieve`          | Retrieval only, no LLM call          |
| DELETE | `/api/v1/chat/{session_id}`      | Clear a session's memory             |

### Bookings

#### `POST /api/v1/bookings` — structured booking

```bash
curl -X POST http://127.0.0.1:8000/api/v1/bookings \
  -H "Content-Type: application/json" \
  -d '{"name":"Jane Doe","email":"jane@example.com",
       "preferred_date":"2026-12-15","preferred_time":"14:30"}'
```

`201 Created` (or `200 OK` with header `X-Booking-Existing: true` when an
identical email/date/time booking already exists — duplicates are never created):

```json
{
  "id": "0d2b9f57-6c3a-4e8f-9a1b-5c7e2f4a8b90",
  "name": "Jane Doe",
  "email": "jane@example.com",
  "preferred_date": "2026-12-15",
  "preferred_time": "14:30",
  "status": "confirmed",
  "session_id": null,
  "notes": null,
  "created_at": "2026-12-08T09:12:44.512345Z"
}
```

#### `POST /api/v1/bookings/chat` — conversational booking

```bash
curl -X POST http://127.0.0.1:8000/api/v1/bookings/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"book-1","message":"I would like to book an interview"}'
```

The assistant asks for whatever is missing. Example responses:

```json
{
  "session_id": "book-1",
  "reply": "Happy to help! What name should I put on the booking?",
  "status": "awaiting_info",
  "missing_fields": ["name", "email", "preferred_date", "preferred_time"],
  "booking": null
}
```

Once every field is present and valid:

```json
{
  "session_id": "book-1",
  "reply": "You're all set, Jane! I've booked your interview for 2026-12-15 at 14:30.",
  "status": "confirmed",
  "missing_fields": [],
  "booking": { "id": "…", "name": "Jane Doe", "email": "jane@example.com",
               "preferred_date": "2026-12-15", "preferred_time": "14:30",
               "status": "confirmed", "created_at": "…" }
}
```

| Method | Path                        | Description                       |
| ------ | --------------------------- | --------------------------------- |
| POST   | `/api/v1/bookings`          | Structured booking (idempotent)   |
| POST   | `/api/v1/bookings/chat`     | Conversational booking            |
| GET    | `/api/v1/bookings`          | List bookings                     |
| GET    | `/api/v1/bookings/{id}`     | Get a booking                     |
| DELETE | `/api/v1/bookings/{id}`     | Cancel a booking (soft delete)    |

---

## How it works

### Ingestion pipeline

`POST /documents` → **validate** (type & size) → **extract text**
(`pypdf` / plain text) → **chunk**:

- `fixed` — fixed-size windows with overlap.
- `recursive` — split on separators (`\n\n`, `\n`, `. `, ` `…) then merge
  pieces up to `chunk_size`, keeping `chunk_overlap` characters of overlap.

→ **embed** each chunk → **upsert** into Qdrant with metadata payload
(`document_id`, `chunk_index`, `filename`, `text`) → **persist** the document and
its chunks in SQLite. If the DB write fails after the vectors were written, the
vectors are cleaned up so the state stays consistent.

### Manual RAG

`POST /chat`:

1. Embed the question.
2. Similarity search in Qdrant (top-K, filtered by `SCORE_THRESHOLD`).
3. Build a prompt with the retrieved context + recent conversation history
   (Redis) and a **grounding system prompt**.
4. Call the LLM; if no context passed the threshold, use the "no-context" system
   prompt so the model refuses to invent an answer.
5. Store the turn back into Redis.

### Conversational booking

The booking flow is a small state machine over Redis-backed draft state:

1. Extract any name / email / date / time present in the message.
2. Validate what we have; invalid values are dropped and re-asked.
3. Ask for the first missing field (in canonical order) with a follow-up
   question.
4. When everything is valid, check for an existing booking with the same
   email + date + time; return the existing one instead of creating a duplicate.
5. Persist the booking and clear the draft.

The reply text is generated by the LLM when available, otherwise a template is
used — so the flow always works.

---

## Testing

The test suite uses **fast, dependency-free doubles**: a deterministic fake
embedder, a fake LLM, in-memory Qdrant and `fakeredis`. No external services or
API keys are needed.

```bash
pip install -r requirements-dev.txt
pytest
```

Coverage:

- `test_chunking.py` — both chunking strategies and their edge cases.
- `test_ingestion.py` — upload/validation/indexing and retrieval.
- `test_chat.py` — RAG answering, grounding, memory and payload validation.
- `test_booking.py` — structured booking, validation, deduplication and the
  conversational flow.

Expected: all tests pass.

---

## Troubleshooting

| Symptom                                                     | Likely cause / fix                                                                 |
| ----------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `/health` shows `"qdrant": false`                           | Qdrant not running/unreachable. Start it or set `QDRANT_USE_MEMORY=true`.          |
| `/health` shows `"redis": false`                            | Redis not running/unreachable. Check `REDIS_URL`.                                   |
| `/chat` returns `502 … LLM is not configured`              | `OPENAI_API_KEY` is empty. Set it in `.env`.                                        |
| Upsert fails with a dimension error                         | `EMBEDDING_DIM` does not match `EMBEDDING_MODEL`.                                   |
| First request is slow                                       | The embedding model is being downloaded/cached on first use.                        |
| `413 Request Entity Too Large`                              | File exceeds `MAX_UPLOAD_SIZE_MB`.                                                  |
| `415 Unsupported Media Type`                                | The file is not `.pdf`, `.txt` or `.md`.                                            |
