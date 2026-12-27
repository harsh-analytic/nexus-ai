# NEXUS

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://nexus-ai-sage-nu.vercel.app)
[![API Docs](https://img.shields.io/badge/API_Docs-Render_FastAPI-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://nexus-api-1f8v.onrender.com/docs)

> **Live App:** https://nexus-ai-sage-nu.vercel.app · **API Health:** https://nexus-api-1f8v.onrender.com/health *(Render Free tier + permanent Neon PostgreSQL `pgvector` + Groq `openai/gpt-oss-120b`; first request after inactivity may take ~30–50 s to cold-start)*

NEXUS is a full-stack, owner-scoped document intelligence platform that answers questions strictly from uploaded PDFs, DOCX files, and operational runbooks using hybrid retrieval (pgvector + PostgreSQL full-text search fused with Reciprocal Rank Fusion). Every answer is verified against retrieved chunk IDs before display—rendering clickable inline `[S#]` citations and source previews when evidence is strong, or explicitly abstaining when it is not. It ships as an isolated, reproducible Docker Compose stack pairing a FastAPI + SQLAlchemy backend, local FastEmbed embeddings, a pluggable local/hosted LLM (`ollama` default, or `gemini` / `groq`), and a React 19 + TypeScript workspace.

## Live Walkthrough & Screenshots

> **Full end-to-end demo recording:** [`docs/demo/nexus-demo.webm`](docs/demo/nexus-demo.webm) (recorded automatically via [`scripts/record_demo.py`](scripts/record_demo.py): Register → Upload `embedded 3/3` → Hybrid RRF Search → Cited Answer + Source Drawer → Fast Abstention → Delete).

### Hybrid RRF Search (pgvector + PostgreSQL FTS)
![Hybrid RRF search showing RRF, cosine similarity, FTS scores, and query-term highlights](docs/demo/search-hybrid.png)

### Grounded Q&A with Clickable Inline Citation & Source Drawer
![Grounded answer with clickable inline citation chip opening the SourceDrawer](docs/demo/ask-citation.png)

### Fast Pre-Generation Abstention on Out-of-Scope Queries
![Amber abstention card triggered by pre-generation relevance gate with 0 ms generation](docs/demo/ask-abstention.png)

## Production Verification (Live, 2026-12-27)

End-to-end headless Playwright verification run against [`https://nexus-ai-sage-nu.vercel.app`](https://nexus-ai-sage-nu.vercel.app) → [`https://nexus-api-1f8v.onrender.com`](https://nexus-api-1f8v.onrender.com) (permanent Neon PostgreSQL `pgvector` `0.8.7`, `LLM_PROVIDER=groq`, `GROQ_MODEL=openai/gpt-oss-120b`):

| Step | Result | Measured Output |
| --- | --- | --- |
| `GET /health` | PASS | `200 OK` in `437.0 ms` (`database: "ok"`, `BAAI/bge-small-en-v1.5`, `openai/gpt-oss-120b`) |
| Create account & workspace load | PASS | `8,439.0 ms` (verified row persisted in Neon `nexus-db`, CORS verified) |
| Upload `incident-response-runbook.txt` | PASS | `embedded 3/3` in `20,346.5 ms` |
| Grounded Ask (`Sev1 incident`) | PASS | `abstained=False`, `citations=1`, total UI `6,031.2 ms` (server `retrieval_ms=3,968.46`, **Groq `generation_ms=708.83`**), clickable `S2` → `SourceDrawer` |
| Out-of-scope Abstention (`2018 FIFA World Cup`) | PASS | `abstained=True`, `reason=low_relevance`, total UI `5,120.1 ms` (server `retrieval_ms=4,144.61`, **`generation_ms=0.0`** — skipped Groq) |
| Delete document cleanup | PASS | `1,497.9 ms`, library empty (`0` docs / `0` chunks remaining in Neon) |
| Browser console / page errors | PASS | `0` console errors, `0` page errors |

*Caveat: Single run on Render Free tier + Neon Free PostgreSQL (`aws-us-west-2`), where `retrieval_ms` includes CPU-based FastEmbed inference on the free instance; `generation_ms` reflects Groq API latency for `openai/gpt-oss-120b`.*

## Try It Yourself

1. Start the stack (`docker compose up -d --build`) and open `http://localhost:3000`.
2. **Create account** on the auth screen to provision an isolated, owner-scoped library.
3. Open **Library** and drag-and-drop `evaluation/corpus/incident-response-runbook.txt` (watch status confirm `embedded 3/3`).
4. Open **Search** → run a **Hybrid (RRF)** query for `restore checksum` or `Sev1 page`, inspect the `RRF`, cosine similarity, and `FTS` scores, and click a result card to open the full-chunk drawer.
5. Open **Ask** → ask `"Who must be paged immediately for a Sev1 incident?"` → inspect the grounded answer badge, server timings, and click an inline `[S#]` chip to preview the exact supporting chunk.
6. Ask `"Who won the 2018 FIFA World Cup?"` → watch the amber **Insufficient evidence** abstention card return in ~0.3–0.4 seconds via the pre-generation relevance gate (no LLM call made).
7. Return to **Library** and click **Delete** → **Confirm delete** to verify owner-scoped cleanup.

## Architecture

```mermaid
flowchart LR
    Browser["Browser (React 19 + TS + Tailwind v4)"]
    Web["nginx (nexus-app-web :3000)"]
    API["FastAPI (nexus-app-api :8001)\nAuth/JWT · Documents · Search · Answers"]
    Embed["FastEmbed (in-process)\nBAAI/bge-small-en-v1.5 (384-d)"]
    DB["PostgreSQL 16 (nexus-app-db :5436)\npgvector + tsvector/GIN"]
    Ollama["Host Ollama (:11434)\nqwen3:4b-instruct"]

    Browser -->|HTTP| Web
    Web -->|/api proxy| API
    API --> Embed
    API --> DB
    API -->|POST /api/chat| Ollama
```

### Grounded Answer & 3-Layer Abstention Pipeline

```mermaid
sequenceDiagram
    participant U as User / Browser
    participant A as FastAPI /answers
    participant R as SemanticSearchService
    participant P as PostgreSQL (pgvector + FTS)
    participant L as Ollama (qwen3:4b-instruct)

    U->>A: POST /answers {query, top_k}
    A->>R: search_hybrid(owner_id, query, top_k)
    R->>P: dense cosine top-20 + plainto_tsquery top-20
    P-->>R: ranked chunks fused via RRF (k=60)
    R-->>A: labeled sources [S1..Sn] + distances/ranks
    alt No matches OR (no lexical hit AND min distance > 0.45)
        A-->>U: Abstain (no_evidence / low_relevance, skips LLM)
    else Evidence passes gate
        A->>L: Prompt with untrusted excerpts + strict JSON format (temp=0)
        L-->>A: JSON {status, answer, citation_chunk_ids}
        alt Invalid JSON or missing keys
            A-->>U: Abstain (invalid_model_output)
        else status != answered or empty
            A-->>U: Abstain (model_insufficient)
        else Unknown citation ID or no valid citations
            A-->>U: Abstain (invalid_citation / no_citations)
        else Verified
            A-->>U: Grounded answer + [S#] citations + sources + timings
        end
    end
```

## Quickstart (One-Command Docker)

**Prerequisites:** Docker Desktop (or Engine with Compose v2) and [Ollama](https://ollama.com/) running locally on the host.

1. Copy the environment template and set a real `JWT_SECRET_KEY`:

   **PowerShell:**
   ```powershell
   Copy-Item .env.example .env
   uv run python -c "import secrets; print(secrets.token_urlsafe(48))"
   # Paste the output as JWT_SECRET_KEY in .env
   ```

   **Bash:**
   ```bash
   cp .env.example .env
   python3 -c "import secrets; print(secrets.token_urlsafe(48))"
   # Paste the output as JWT_SECRET_KEY in .env
   ```

2. Pull the local generation model:
   ```bash
   ollama pull qwen3:4b-instruct
   ```

3. Build and start the isolated stack:
   ```bash
   docker compose up -d --build
   ```

- **Web UI:** http://localhost:3000
- **API Docs (Swagger):** http://localhost:8001/docs
- **Health Check:** http://localhost:8001/health

> **Isolation note:** Compose uses project name `nexus-app`, containers `nexus-app-db` / `nexus-app-api` / `nexus-app-web`, volume `nexus_app_pgdata`, network `nexus_app_net`, and host ports `3000` (web), `8001` (API), and `127.0.0.1:5436` (DB). Database credentials are prefixed with `NEXUS_DB_*` (`NEXUS_DB_USER`, `NEXUS_DB_PASSWORD`, `NEXUS_DB_NAME`) so ambient `POSTGRES_*` environment variables on a developer's host cannot collide or break `DATABASE_URL` parsing.

### Smoke Test & Evaluation

```bash
# End-to-end API smoke test (register -> upload -> hybrid search -> cited answer -> abstention -> cross-user 404 -> delete)
docker compose exec api python scripts/smoke_test.py

# Full RAG evaluation against the live API (from host, writes evaluation/results/latest.json)
uv run python scripts/eval_rag.py --base-url http://localhost:8001

# Or inside the API container (writes evaluation/results/latest.json inside the container)
docker compose exec api python scripts/eval_rag.py
```

## Live Public Deployment (Render + Vercel)

NEXUS runs locally with Ollama by default (`LLM_PROVIDER=ollama`), and supports hosted `groq` or `gemini` generation for zero-GPU public hosting with no code changes:

1. **Deploy the Backend + PostgreSQL (`pgvector`) on Render:**
   - Open [Render Dashboard](https://dashboard.render.com/) → **New → Blueprint** → connect `harsh-analytic/nexus-ai` (uses [`render.yaml`](render.yaml)).
   - Set `LLM_PROVIDER` to `groq` (default in Blueprint) or `gemini`, and add `GROQ_API_KEY` or `GEMINI_API_KEY` as a secret environment variable.
   - Render provisions PostgreSQL 16 + `nexus-api` (Dockerfile auto-runs `alembic upgrade head`, which installs `CREATE EXTENSION IF NOT EXISTS vector`, and normalizes Render's `postgres://`/`postgresql://` URL to `postgresql+asyncpg://`). Verify `https://<your-render-service>.onrender.com/health` returns `200`.

2. **Deploy the Frontend on Vercel:**
   - Open [Vercel Dashboard](https://vercel.com/new) → import `harsh-analytic/nexus-ai` and set **Root Directory** to `frontend` (uses [`frontend/vercel.json`](frontend/vercel.json) for SPA rewrites and security headers).
   - Add environment variable `VITE_API_URL=https://<your-render-service>.onrender.com` and click **Deploy**.

3. **Connect CORS & Verify:**
   - Copy your deployed Vercel URL (e.g. `https://nexus-ai.vercel.app`) into `CORS_ORIGINS` on the Render `nexus-api` service and redeploy.
   - Open your Vercel URL, create an account, upload a `.txt`/`.pdf`, and verify hybrid search, cited answers, and abstention end-to-end.

## Evaluation Results

All numbers below were measured directly by running `uv run --offline python scripts/eval_rag.py --base-url http://localhost:8001` against the live Docker stack and recorded in [`evaluation/results/latest.json`](evaluation/results/latest.json).

- **Dataset:** `nexus_e2e_v1` — 5 synthetic operational docs (15 chunks total), 20 answerable questions, 8 unanswerable questions (5 near-domain distractors + 3 off-domain)
- **Models:** embedding=`BAAI/bge-small-en-v1.5`, generation=`qwen3:4b-instruct`
- **Config:** `top_k=5`, `RAG_MAX_SEMANTIC_DISTANCE=0.45` (server default, not tuned to the dataset)
- **Timestamp:** `2026-12-23T18:35:47Z`

| Retrieval Metric | Hybrid (RRF) | Semantic Only |
| --- | ---: | ---: |
| Hit@1 | 90.0% | 90.0% |
| Hit@3 | 100.0% | 100.0% |
| Hit@5 | 100.0% | 100.0% |
| MRR@5 | 0.950 | 0.942 |

| Generation & Safety Metric | Measured Result |
| --- | ---: |
| Answered rate (answerable) | 18/20 (90.0%) |
| False abstentions | 2 (`invalid_citation`: 2) |
| Citation presence (among answered) | 100.0% |
| Evidence chunk cited | 90.0% |
| Keyword accuracy | 90.0% |
| Abstention accuracy (unanswerable) | 8/8 (100.0%) |
| Abstention reasons (unanswerable) | `model_insufficient`: 5, `low_relevance`: 3 |
| Client `/answers` latency (p50 / p95 / max) | 42,272.6 / 54,913.0 / 66,690.0 ms |
| Mean server retrieval / generation | 380.8 / 36,925.1 ms |

### Honest Caveats

- **Small synthetic corpus:** 5 documents (15 chunks) and 28 questions are enough for transparent regression checks and portfolio verification, not statistically definitive production benchmarking.
- **Hybrid ≈ semantic here:** Most questions are clean natural-language paraphrases, so dense retrieval already hit 100% by rank 3. Hybrid RRF still nudged MRR@5 from `0.942` to `0.950` (`ir-01` moved rank 3 → rank 2); RRF's larger real-world advantage appears on exact IDs, acronyms, and rare terms.
- **Pre-generation distance gate (`0.45`):** Set a priori without tuning. The 3 off-domain unanswerable queries had closest cosine distances of `0.5025–0.5841` and were rejected by the `low_relevance` gate in `336–433 ms` without calling Ollama. The 5 near-domain unanswerable distractors (`0.3275–0.4108`) fell below the gate and were correctly abstained by the LLM (`model_insufficient`).
- **2 false abstentions (`invalid_citation`):** On `iam-03` and `iam-04`, retrieval found the exact evidence chunk at rank 2 and rank 1, but `qwen3:4b-instruct` emitted an unverified citation string. Rather than silently showing an unverified citation, Layer 3 abstained—demonstrating the intentional precision-over-recall safety tradeoff.
- **Single local latency run:** Latency figures reflect one run against a local 4B Ollama model on this machine; hosted API models or faster inference hardware would materially reduce generation latency.
- **Keyword accuracy is a coarse proxy:** Substring keyword matching confirms key facts appear alongside the cited chunk, but does not replace human entailment grading.
- **Separate synthetic retrieval benchmark:** The repo also retains [`backend/app/scripts/evaluate_rag.py`](backend/app/scripts/evaluate_rag.py) for quick offline in-memory or isolated-PostgreSQL `Recall@K` checks against `backend/app/evaluation/data/rag_eval_v1.json`.

## API Reference

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | No | Checks API + PostgreSQL connectivity (`200` / `503`), reports active model names |
| `GET` | `/health/database` | No | Minimal database readiness probe |
| `POST` | `/auth/register` | No | Create a user account (Argon2 password hash) |
| `POST` | `/auth/login` | No | OAuth2 password flow returning a Bearer JWT |
| `GET` | `/auth/me` | Bearer | Current authenticated user profile |
| `POST` | `/documents/` | Bearer | Upload `.pdf`, `.docx`, or `.txt` (≤10 MB), chunk, persist, embed synchronously |
| `GET` | `/documents/` | Bearer | List caller-owned documents with `chunk_count` and `embedded_chunk_count` |
| `GET` | `/documents/{document_id}` | Bearer | Get single owner-scoped document (`404` for non-owners) |
| `DELETE` | `/documents/{document_id}` | Bearer | Delete owner-scoped document and its chunks (`204`, `404` for non-owners) |
| `POST` | `/search/semantic` | Bearer | Dense pgvector cosine distance search (owner-scoped) |
| `POST` | `/search/hybrid` | Bearer | RRF-fused pgvector + PostgreSQL FTS search with `rrf_score`, `semantic_distance`, `keyword_rank`, and `matched_by` |
| `POST` | `/answers` | Bearer | Grounded RAG Q&A with `[S#]` citations, full retrieved `sources`, `abstention_reason`, and `timings` |

## Engineering & Security Decisions

- **Authentication & Data Isolation:** Stateless HS256 JWTs signed with `JWT_SECRET_KEY`, Argon2 password hashing via `pwdlib`, and explicit `owner_id` filtering on every document read, delete, semantic query, keyword query, and RAG call (returning `404` instead of `403` to avoid ID enumeration).
- **Configurable CORS & Security Headers:** Allowed origins come from `CORS_ORIGINS`. FastAPI and nginx attach `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` (on API responses).
- **Request Tracing & Sanitized Errors:** Middleware validates incoming `X-Request-ID` headers (`^[A-Za-z0-9-]{1,64}$`) or mints a UUID, logs method/path/status/duration without logging bodies or secrets, and catches unhandled exceptions with a generic `500` JSON payload containing only `detail` and `request_id`. SQL query echo defaults to `false`.
- **Bounded LLM Output & Prompt Safety:** Ollama calls use `temperature: 0`, `format: json`, and `num_predict` (`GENERATION_MAX_TOKENS=512`). Retrieved context is capped by `RAG_CONTEXT_CHAR_BUDGET` (`12000`), answers are capped at `4000` chars, and excerpts are explicitly framed as untrusted reference text.
- **Container Hardening:** The API image pre-downloads the FastEmbed model at build time and runs as non-root user `nexus`. Nginx caps uploads at `12m` and runs a 300s proxy read timeout for local LLM calls.

## Engineering Tradeoffs & Interview Talking Points

- **Reciprocal Rank Fusion (RRF) vs score normalization:** Cosine distance (`[0, 2]`) and PostgreSQL `ts_rank_cd` (unbounded) live on incompatible scales. RRF (`1 / (60 + rank)`) fuses ranks cleanly without brittle min-max calibration per query.
- **Validate-before-display vs token streaming:** Streaming raw JSON tokens from a 4B model would leak unvalidated text or fabricated citations to the user before integrity checks run. NEXUS intentionally buffers, validates JSON, verifies every citation against retrieved chunk IDs, strips unknown `[S#]` markers, and only then renders the response (showing a live elapsed timer while waiting).
- **Synchronous embedding at upload vs background queue:** Embedding runs inline after committing chunks so uploaded documents are immediately searchable in the single-container demo. The schema already includes durable retry columns (`embedding_status`, `embedding_attempts`, `embedding_next_retry_at`, `embedding_last_error`) and `backend/app/scripts/backfill_embeddings.py` so a worker queue can be attached without migrating tables.
- **`localStorage` JWT vs `httpOnly` cookies:** `localStorage` keeps cross-origin local dev (`:5173` → `:8001`) simple and matches the OAuth2 Bearer API contract; in a hardened multi-tenant production deployment, migrating to `SameSite=Lax`/`Strict` `httpOnly` cookies with CSRF protection would reduce XSS token exposure.
- **Local Ollama vs hosted LLMs:** Local `qwen3:4b-instruct` keeps document data private and eliminates API costs, at the tradeoff of ~37s mean generation latency and occasional JSON/citation slips (which Layer 2–3 catch). The `GenerationProvider` protocol lets you swap in a hosted provider cleanly.
- **Fixed-size character chunking (`1000` chars, `150` overlap):** Simple, deterministic, and dependency-free. A natural next improvement would be Markdown/heading-aware or sentence-boundary splitting.
- **Rate limiting:** Login/registration and `/answers` endpoints do not yet enforce per-IP/per-user rate limiting; placing a Redis-backed limiter or reverse-proxy limit in front is a clear production hardening item.

## Tests & Local Development

### Automated Tests
```bash
# Backend unit & API tests (pytest configured in pyproject.toml)
uv run --offline pytest -q
# Latest run: 67 passed, 3 skipped (3 Postgres-integration tests gated on POSTGRES_INTEGRATION_DATABASE_URL)

# Frontend type-check, build, and lint
cd frontend
npm run build
npm run lint
```

### Running Without Docker (API + Frontend)
```bash
# Start only PostgreSQL from Compose
docker compose up -d db

# Copy .env.example -> .env and set JWT_SECRET_KEY (DATABASE_URL points to 127.0.0.1:5436)
uv run alembic upgrade head
uv run uvicorn backend.app.main:app --reload --port 8001

# In a second terminal
cd frontend
npm run dev
# Opens http://localhost:5173 (proxies /api -> http://127.0.0.1:8001)
```

## Project Structure

```text
nexus-ai/
├── backend/app/
│   ├── api/            # FastAPI routers (auth, documents, search, answers)
│   ├── core/           # pydantic-settings config, JWT/Argon2 security
│   ├── db/             # Async SQLAlchemy engine & session factory
│   ├── models/         # User, Document, DocumentChunk (pgvector + FTS)
│   ├── schemas/        # Pydantic request/response contracts
│   ├── services/       # Chunking, extraction, FastEmbed, hybrid search, RAG, Ollama
│   ├── scripts/        # backfill_embeddings.py, legacy evaluate_rag.py
│   └── tests/          # Unit, API, RAG, and gated PostgreSQL integration tests
├── frontend/src/
│   ├── components/     # AuthScreen, AppShell, LibraryView, SearchView, AskView, SourceDrawer
│   ├── context/        # AuthContext (token persistence, /auth/me check, 401 handling)
│   └── lib/            # Typed API client, query-term highlighter
├── evaluation/
│   ├── corpus/         # 5 synthetic operational .txt documents
│   ├── questions.json  # nexus_e2e_v1 (20 answerable, 8 unanswerable)
│   └── results/        # latest.json measured evaluation output
├── docs/demo/          # Recorded Playwright demo video + high-res UI screenshots
├── scripts/
│   ├── eval_rag.py     # Live end-to-end RAG evaluation script
│   ├── smoke_test.py   # 11-step live API verification script
│   └── record_demo.py  # Automated Playwright demo & screenshot generator
├── CAREER_ASSETS.md    # GitHub metadata, tailored resume bullets, LinkedIn post, demo script
├── Dockerfile          # Non-root Python 3.14 + uv API image with pre-cached FastEmbed model
├── docker-compose.yml  # Isolated nexus-app stack (db, api, web)
├── render.yaml         # Render Blueprint (FastAPI Docker service + PostgreSQL 16)
└── frontend/vercel.json # Vercel SPA rewrite & security headers config
```

## Known Limitations

- Local 4B Ollama generation averages ~37s per answer on this machine (pre-generation gated abstentions return in ~0.3–0.4s).
- Strict citation validation caused 2/20 false abstentions on answerable questions with `qwen3:4b-instruct`.
- No streaming tokens (intentional tradeoff for pre-display citation integrity).
- No login or generation rate limiting, password reset, or background embedding worker daemon yet.
- Evaluation corpus is small and synthetic (5 docs, 28 questions).
