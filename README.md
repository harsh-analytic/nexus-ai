# NEXUS

**NEXUS** is a local-first document retrieval and grounded question-answering
API. It addresses a common operations knowledge problem: finding relevant
passages in private documents and answering questions with traceable citations
instead of unsupported free-form responses.

The repository contains a FastAPI backend. It does not currently include a
frontend or a deployment platform.

## Key features

- Authenticated user registration, login, and role checks using bearer tokens.
- PDF, DOCX, and TXT ingestion with extracted text and overlapping chunks.
- Local 384-dimensional embeddings with FastEmbed and PostgreSQL/pgvector
  cosine search.
- Internal hybrid retrieval combining vector and PostgreSQL full-text search
  with reciprocal rank fusion.
- Grounded answer generation through a local Ollama service, with citation
  validation and explicit abstention.
- Bounded embedding retry state and a command for backfilling eligible chunks.
- A small version-controlled synthetic retrieval evaluation dataset.

## Technology stack

| Area | Implementation |
|---|---|
| Language/runtime | Python 3.14 or newer |
| API | FastAPI |
| Persistence | PostgreSQL, SQLAlchemy async, asyncpg |
| Vector search | pgvector; 384-dimensional embeddings |
| Full-text search | PostgreSQL English `tsvector`, `plainto_tsquery`, and GIN index |
| Migrations | Alembic |
| Embeddings | FastEmbed, `BAAI/bge-small-en-v1.5` |
| Answer generation | Local Ollama; default model `qwen3:4b-instruct` |
| Document parsing | pypdf and python-docx; UTF-8 text |
| Configuration | Pydantic Settings |
| Tests | pytest and pytest-asyncio |

## Architecture

```mermaid
flowchart TD
    Client[Client]
    API[FastAPI]
    Auth[Authentication and authorization for protected routes]
    Ingest[Document ingestion]
    Extract[PDF / DOCX / TXT text extraction]
    Chunk[Text chunking]
    Embed[FastEmbed embeddings]
    Store[(PostgreSQL + pgvector)]

    Client --> API
    API -->|Protected routes only| Auth
    Auth --> Ingest --> Extract --> Chunk --> Store
    Store --> Embed --> Store

    Auth --> Query[Question]
    Query --> Semantic[Semantic vector search]
    Query --> FullText[PostgreSQL full-text search<br/>internal service; no public keyword endpoint]
    Store --> Semantic
    Store --> FullText
    Semantic --> RRF[Reciprocal Rank Fusion]
    FullText --> RRF
    RRF --> Ranked[Ranked chunks]
    Ranked --> Ollama[Local Ollama]
    Ollama --> Check[Citation validation / abstention]
    Check --> Response[API response]
    Response --> API --> Client
```

## Document ingestion and indexing

1. An authenticated user uploads a PDF, DOCX, or TXT file (maximum 10 MiB).
2. The API extracts text, rejects unsupported, encrypted, empty, or unreadable
   documents, and splits text into 1,000-character chunks with 150-character
   overlap.
3. The document and chunks are committed to PostgreSQL.
4. FastEmbed generates a 384-dimensional vector for each eligible chunk.
   Vectors are stored with their model and revision metadata; a chunk is
   eligible for semantic retrieval only when its embedding is completed for
   the configured model and revision.
5. The full-text migration adds a stored generated English `tsvector` column
   and a GIN index. PostgreSQL maintains that vector from the chunk content.

Embedding generation happens after the document and chunks are committed. An
embedding error does not remove the uploaded content; the chunk remains
eligible for retry/backfill according to its state. Retry attempts are bounded.
Once a chunk reaches `FAILED`, the normal backfill query excludes it, so it is
not automatically retried by that command.

## Semantic and hybrid retrieval

The public `POST /search/semantic` endpoint uses owner-scoped pgvector cosine
search. It filters to completed embeddings for the active model and revision.

Hybrid retrieval is an **internal service capability**, used by the grounded
answer path; it is not a public keyword-search endpoint. It combines:

- Up to 20 semantic candidates from pgvector.
- Up to 20 keyword candidates from PostgreSQL full-text search using
  `plainto_tsquery('english', query)` and `ts_rank_cd`.
- Reciprocal Rank Fusion (RRF) with constant `k = 60`, deduplication by chunk
  UUID, UUID-ascending tie-breaking, and a default final limit of 5.

Both retrieval paths enforce document ownership. The public semantic API
remains separate from internal hybrid retrieval.

## Grounded answer generation

`POST /answers` retrieves owner-scoped hybrid matches and sends only the
selected excerpts to the configured local Ollama endpoint. The prompt asks the
model to return structured JSON with source chunk IDs.

NEXUS accepts citations only when they refer to chunks included in the
retrieved context. Invalid output, unsupported status, missing citations, or
fabricated citation IDs produce an explicit abstention rather than an
uncited answer. If retrieval produces no context, NEXUS abstains without
calling the generation provider. Provider unavailability is returned as a
service-unavailable response.

## API reference

Protected routes require a bearer access token. Health checks, registration,
and login are public.

| Method | Path | Purpose | Authentication |
|---|---|---|---|
| `GET` | `/health` | API health and version | Public |
| `GET` | `/health/database` | Check database connectivity | Public |
| `POST` | `/auth/register` | Create an account | Public |
| `POST` | `/auth/login` | Verify credentials and issue a bearer token | Public |
| `GET` | `/auth/me` | Return the current user | Bearer token required |
| `GET` | `/auth/admin-check` | Check administrator access | Bearer token required; admin role |
| `POST` | `/documents/` | Upload and index a document | Bearer token required |
| `GET` | `/documents/` | List the current user’s documents | Bearer token required |
| `GET` | `/documents/{document_id}` | Get one owned document | Bearer token required |
| `POST` | `/search/semantic` | Search owned chunks semantically | Bearer token required |
| `POST` | `/answers` | Generate a grounded answer or abstention | Bearer token required |

There is no public `/search/keyword` route.

## Prerequisites and local setup

- Python 3.14 or newer.
- [`uv`](https://docs.astral.sh/uv/).
- Docker Compose and a local PostgreSQL service using the repository’s
  pgvector image configuration.
- [Ollama](https://ollama.com/) for answer generation.

From the repository root:

1. Install the project and development dependencies:

   ```powershell
   uv sync
   ```

2. Configure the required environment variables described below in a local,
   untracked `.env` file. Set `DATABASE_URL` to the local PostgreSQL service
   and use a locally managed `JWT_SECRET_KEY`; do not commit secrets.

3. Start the Compose PostgreSQL service:

   ```powershell
   docker compose up -d postgres
   ```

4. Before applying migrations, verify locally that the resolved
   `DATABASE_URL` targets the intended database. Do not print or share
   passwords or other secrets. Then run:

   ```powershell
   uv run alembic -c alembic.ini upgrade head
   ```

5. In a separate terminal, pull the configured Ollama model:

   ```powershell
   ollama pull qwen3:4b-instruct
   ```

   If Ollama is not already running as a local service, start it with:

   ```powershell
   ollama serve
   ```

6. Start the API:

   ```powershell
   uv run fastapi dev backend/app/main.py
   ```

The development Compose service publishes PostgreSQL on host port `5433`.
The application reads configuration from the environment and `.env`; Alembic
uses the configured `DATABASE_URL`. The embedding model is downloaded lazily
on first use into the configured cache directory unless it is already present.

## Environment configuration

Configure the applicable variables through the process environment or a local
`.env` file. Values are intentionally omitted. The application settings are
loaded by Pydantic Settings; `HF_HUB_OFFLINE` is read by the Hugging Face
libraries, and `POSTGRES_INTEGRATION_DATABASE_URL` is read directly by the
evaluation and PostgreSQL test tooling.

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | Async SQLAlchemy PostgreSQL connection |
| `JWT_SECRET_KEY` | Signing key for access tokens; required |
| `JWT_ALGORITHM` | JWT signing algorithm |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | Token lifetime |
| `EMBEDDING_MODEL` | FastEmbed model identifier |
| `EMBEDDING_MODEL_REVISION` | Stored embedding revision |
| `EMBEDDING_DIMENSIONS` | Embedding vector dimension |
| `EMBEDDING_MODEL_CACHE_DIR` | Local model cache directory |
| `EMBEDDING_BATCH_SIZE` | Embedding batch size |
| `EMBEDDING_RETRY_DELAY_SECONDS` | Base delay for retry scheduling |
| `EMBEDDING_MAX_ATTEMPTS` | Maximum embedding attempts before `FAILED` |
| `GENERATION_PROVIDER` | Generation provider selector; Ollama is implemented |
| `GENERATION_MODEL` | Ollama model name |
| `GENERATION_BASE_URL` | Ollama service base URL |
| `GENERATION_TIMEOUT_SECONDS` | Generation request timeout |
| `RAG_DEFAULT_TOP_K` | Default answer retrieval count |
| `RAG_MAX_TOP_K` | Maximum answer retrieval count |
| `RAG_CONTEXT_CHAR_BUDGET` | Maximum characters assembled for model context |
| `HF_HUB_OFFLINE` | Request offline model loading |
| `POSTGRES_INTEGRATION_DATABASE_URL` | Optional URL for isolated PostgreSQL integration/evaluation commands only |

Keep `.env` out of version control. The database-backed evaluation validates
that its integration URL targets exactly `127.0.0.1:5434/nexus_test`; it does
not use `DATABASE_URL` as a fallback.

## Database migrations and startup

Alembic migrations create the application tables, enable pgvector, add
embedding metadata, then add the generated full-text column and GIN index.
Alembic reads `DATABASE_URL` through the application settings. **Before
running a migration, verify locally that the resolved `DATABASE_URL` targets
the intended database. Do not print or share its password or other secrets.**
No target-validation command is provided by this repository.

Run migrations from the repository root:

```powershell
uv run alembic -c alembic.ini upgrade head
```

`alembic upgrade head` changes the target database schema. Start PostgreSQL
with Compose, start Ollama if using `/answers`, then start FastAPI as shown in
local setup.

## Tests and evaluation

Run the test suite with the PostgreSQL integration URL unset:

```powershell
uv run --no-sync python -m pytest -p no:cacheprovider
```

The PostgreSQL tests in `test_semantic_search_postgres.py` use
`drop_all()`/`create_all()` and drop their test tables during cleanup. Only run
them with a disposable PostgreSQL database. The database-backed evaluation
test in `test_rag_evaluation_postgres.py` instead uses a uniquely owned
synthetic corpus and explicit row cleanup; it does not drop tables or change
Alembic state.

Run the default, database-free evaluation approximation:

```powershell
uv run --no-sync python -m backend.app.scripts.evaluate_rag --top-k 3
```

Run the production PostgreSQL retrieval comparison only after configuring
`POSTGRES_INTEGRATION_DATABASE_URL` for the dedicated disposable test database:

```powershell
uv run --no-sync python -m backend.app.scripts.evaluate_rag --postgres --top-k 3
```

The PostgreSQL mode validates its exact host, port, database, and full-text
migration, then compares production `search()` and `search_hybrid()` against
the same synthetic corpus and queries. It commits a uniquely owned synthetic
user, documents, and chunks for the run and removes only those rows afterward.
It does not run migrations, drop tables, or fall back to in-memory retrieval.

To backfill eligible embeddings:

```powershell
uv run --no-sync python -m backend.app.scripts.backfill_embeddings --batch-size 32 --max-batches 10
```

The batch size and batch count must be positive. The backfill stops on an empty
batch or a failed batch; chunks already marked `FAILED` are not candidates for
normal backfill.

## Evaluation results and limitations

The version-controlled `rag_eval_v1` dataset has **3 synthetic passages**,
**3 answerable queries**, and **2 insufficient-evidence queries**. Recall@K is
the number of answerable queries with at least one expected relevant passage
in the top K, divided by the number of answerable queries.

The observed PostgreSQL-backed `rag_eval_v1` result at `K = 3` was:

| Retrieval path | Hits | Recall@3 |
|---|---:|---:|
| Semantic-only | 3/3 | 1.0 |
| Hybrid (PostgreSQL full-text + vector search + RRF) | 3/3 | 1.0 |

This small result does **not** show that hybrid retrieval is superior. At
`K = 3`, the limit equals the entire three-passage corpus, so this dataset is
too small and the cutoff too broad to establish comparative retrieval
quality. The in-memory evaluator is separately labeled an approximation: its
cosine ranking is calculated in memory, and its keyword ranker uses token
overlap rather than PostgreSQL full-text ranking. Neither evaluation measures
answer quality, faithfulness, latency, or production-scale behavior.

## Security considerations and current limitations

- Protected document, semantic-search, and answer endpoints use bearer-token
  authentication and apply owner scoping in their data access paths.
- Passwords are hashed with `pwdlib`; the JWT signing key must be configured
  locally and kept out of source control.
- Retrieved excerpts are treated as untrusted reference text in the
  generation prompt, and citations are checked against retrieved chunk IDs.
- The generation implementation currently supports local Ollama only; the
  provider protocol is not evidence that additional providers are available.
- Embedding retries are bounded. Exhausted `FAILED` chunks need an explicit
  recovery mechanism; the normal backfill command does not retry them.
- The evaluation set is synthetic and very small. Broader, independently
  labeled relevance data and more informative cutoffs are needed to assess
  retrieval quality.
- The repository does not currently provide a frontend, streaming answers,
  deployment configuration, rate limiting, or a workflow for administratively
  retrying failed embeddings.

## Roadmap

- Expand the synthetic benchmark and add a larger, carefully labeled
  evaluation corpus with meaningful Recall@K cutoffs.
- Add an explicit and auditable recovery path for chunks in terminal
  `FAILED` embedding state.
- Improve observability for ingestion, embedding retries, retrieval quality,
  and provider errors.
- Evaluate hybrid ranking changes against fixed relevance judgments before
  changing the production retrieval behavior.
