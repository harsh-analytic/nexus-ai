# NEXUS — Career & Portfolio Assets

All metrics below are taken directly from [`evaluation/results/latest.json`](evaluation/results/latest.json) (`nexus_e2e_v1`: 5 synthetic operational documents, 15 chunks, 20 answerable + 8 unanswerable questions, `top_k=5`, `BAAI/bge-small-en-v1.5` + local Ollama `qwen3:4b-instruct`), live production Playwright verification against Render + Vercel (`GROQ_MODEL=openai/gpt-oss-120b`, `2026-12-26`), `uv run pytest` (`66 passed, 3 skipped`), and `scripts/smoke_test.py` (`11/11` passed).

---

## 1. GitHub Repository Metadata

**Live Demo URL:** https://nexus-ai-sage-nu.vercel.app (API: https://nexus-api-1f8v.onrender.com/docs)

**1-Line Description:**
> Full-stack, owner-scoped RAG platform with pgvector + PostgreSQL FTS hybrid retrieval (RRF), verified inline citations, 3-layer abstention, reproducible evals, and isolated Docker Compose.

**8 Repository Topics / Tags:**
1. `rag`
2. `pgvector`
3. `hybrid-search`
4. `fastapi`
5. `react`
6. `typescript`
7. `ollama`
8. `docker-compose`

---

## 2. Tailored ATS-Friendly Resume Bullets

### Backend Engineer
- Architected an async FastAPI + SQLAlchemy + PostgreSQL 16 (`pgvector` + `tsvector`/GIN) document intelligence backend with owner-scoped RBAC/JWT (`HS256` + Argon2) data isolation, configurable CORS, `X-Request-ID` tracing, security headers, and sanitized `200`/`503` health checks.
- Implemented Reciprocal Rank Fusion (`k=60`) hybrid search (`POST /search/hybrid`) combining 384-d `BAAI/bge-small-en-v1.5` cosine distance and PostgreSQL `plainto_tsquery`/`ts_rank_cd` full-text ranking, achieving `100%` Hit@3 and `0.950` MRR@5 (vs `0.942` semantic-only) at `380.8 ms` mean server retrieval latency.
- Containerized the 3-service stack (`db`, non-root `python:3.14-slim` + `uv` `api` with pre-cached embeddings, `nginx` `web`) with isolated Compose project/network/volume/env naming, automated Alembic migrations, `66` passing unit/API tests, an 11-step live smoke test suite, and live deployment on Render + Vercel.

### Full-Stack Engineer
- Built NEXUS end-to-end—a dark, responsive React 19 + TypeScript + Tailwind v4 workspace backed by FastAPI and PostgreSQL—supporting JWT auth with 401 session recovery, drag-and-drop `.pdf`/`.docx`/`.txt` ingestion with live chunk-embedding status, owner-scoped deletion, and an nginx `/api` reverse proxy.
- Engineered an interactive retrieval & Q&A UX featuring a Hybrid (RRF) vs Semantic-only toggle, query-term highlighting, visual similarity/RRF/FTS score cards, clickable inline `[S#]` citation chips linked to a slide-over `SourceDrawer`, and a distinct amber abstention state exposing the abstention reason and closest retrieved chunks.
- Delivered zero-error TypeScript/Vite production builds (`tsc -b && vite build`, `0` oxlint errors) and verified the complete browser workflow (signup → upload `embedded 3/3` → hybrid search → cited answer → out-of-scope abstention → inline delete) with `0` console errors.

### Applied AI Engineer
- Designed a grounded RAG pipeline with a 3-layer abstention architecture—(1) pre-generation cosine-distance/lexical relevance gate (`0.45` threshold), (2) strict JSON schema enforcement at `temperature=0` with bounded `num_predict` and context character budgets, and (3) chunk-ID/label citation integrity verification that rejects unverified citations before display—serving live production answers in `687.14 ms` generation latency via Groq (`openai/gpt-oss-120b`) and `0.0 ms` generation on out-of-scope queries.
- Built a reproducible live evaluation harness (`scripts/eval_rag.py`) across a 5-document, 28-question operational benchmark (`20` answerable, `8` unanswerable), measuring `100%` Hit@3/`Hit@5` (`0.950` MRR@5), `100%` citation presence among answered queries (`18/18`), `90%` keyword accuracy, and `100%` abstention accuracy (`8/8`: `5` `model_insufficient`, `3` `low_relevance` gated in `336–433 ms` without invoking the LLM).
- Prioritized precision over recall on a local 4B model (`qwen3:4b-instruct` via Ollama): surfaced and documented `2/20` false abstentions caused by strict citation validation rejecting malformed model citations rather than displaying unverified claims, and intentionally traded token streaming for pre-display citation verification.

---

## 3. LinkedIn Launch Post

Most RAG demos stop at "stuff top-k chunks into a prompt and pray." I wanted to build something I'd actually defend in a senior engineering review—so I built and deployed **NEXUS**, a full-stack, owner-scoped document intelligence platform live on Vercel + Render (and reproducible locally in one `docker compose up -d --build` command).

What makes NEXUS different under the hood:
- **Hybrid Retrieval (RRF, k=60):** Fuses 384-d `pgvector` cosine distance (`BAAI/bge-small-en-v1.5` via FastEmbed) with PostgreSQL `tsvector`/GIN full-text search—all strictly scoped by `owner_id`.
- **3-Layer Abstention (instead of hallucinating):**
  1. Pre-generation relevance gate skips the LLM entirely when there are no lexical hits and semantic distance exceeds `0.45` (`0.0 ms` generation in production; `336–433 ms` total local latency vs `~37 s` for local generation).
  2. Strict JSON output + `temperature=0` + bounded context/token budgets.
  3. Post-generation citation verification checks every inline `[S#]` citation against retrieved chunk IDs before anything reaches the UI.
- **Honest, Reproducible Evals & Live Production Check:**
  - Offline benchmark (`scripts/eval_rag.py`, 5 docs / 28 questions, local `qwen3:4b-instruct`): Hybrid Hit@3 / Hit@5 **100%** · MRR@5 **0.950** (vs `0.942` semantic-only) · Citation presence **100%** (`18/18` answered) · Unanswerable abstention **100%** (`8/8`) · **2/20** false abstentions from strict citation validation rejecting malformed 4B model citations (kept intentionally for precision over recall).
  - Live production Playwright check (`https://nexus-ai-sage-nu.vercel.app`, Groq `openai/gpt-oss-120b`): **6/6 pass**, **0 console errors**, **`687.14 ms`** generation latency on grounded answers, **`0.0 ms`** generation on out-of-scope abstention.
- **Production Hygiene:** FastAPI + Async SQLAlchemy + Alembic, React 19 + TypeScript + Tailwind v4, pluggable `ollama` / `groq` / `gemini` providers, `66` passing backend tests, `11/11` live smoke checks, non-root containers, and zero hardcoded secrets.

Try the live app: https://nexus-ai-sage-nu.vercel.app
Check out the code, architecture diagrams, and evaluation report on GitHub: https://github.com/harsh-analytic/nexus-ai

#AppliedAI #RAG #FastAPI #PostgreSQL #pgvector #React #TypeScript #SoftwareEngineering

---

## 4. 60-Second Screen-Recording Demo Script

**Setup before hitting record:**
- Ensure `docker compose up -d` is running (`http://localhost:3000` live) and Ollama has `qwen3:4b-instruct` warmed up.
- Keep `evaluation/corpus/incident-response-runbook.txt` ready in your file picker.

| Time | Screen / Action | Voiceover / On-Screen Beat |
| --- | --- | --- |
| **0:00–0:08** | Open `http://localhost:3000` → click **Create account** → sign up with a fresh email/password. | "NEXUS is an owner-scoped RAG workspace built on FastAPI, pgvector + Postgres FTS, local Ollama, and React 19. Every account gets an isolated document index." |
| **0:08–0:18** | Click **Library** → drag-and-drop `incident-response-runbook.txt` → point at `Processed` and `embedded 3/3` badge + `API & DB online` indicator in sidebar. | "Uploading a runbook extracts text, chunks it, indexes Postgres full-text search, and generates 384-d FastEmbed vectors synchronously—`3/3` chunks embedded." |
| **0:18–0:30** | Click **Search** → ensure **Hybrid (RRF)** is selected → search `Sev1 page` → point at `RRF`, `Sim`, and `FTS` scores + highlighted terms → click result `#1` to open `SourceDrawer`, then press `Esc`. | "Hybrid search fuses pgvector and Postgres FTS with Reciprocal Rank Fusion so you can inspect exact scores and full chunk text." |
| **0:30–0:44** | Click **Ask** → submit `"Who must be paged immediately for a Sev1 incident?"` → highlight the green **Grounded** badge, retrieval/generation timings, and click an inline `[S#]` chip to open the supporting chunk in `SourceDrawer`, then close it. | "Every claim is validated against retrieved chunk IDs before display—clicking `[S1]` jumps straight to the exact source passage." |
| **0:44–0:53** | Submit `"Who won the 2018 FIFA World Cup?"` → highlight the amber **Insufficient evidence — NEXUS declined to answer** card (`Pre-generation relevance gate`, `generation 0 ms`). | "On out-of-scope queries, the pre-generation distance gate abstains in under half a second without even calling the LLM." |
| **0:53–1:00** | Click **Library** → click **Delete** → **Confirm delete** → show empty library state. | "Owner-scoped delete cleans up the document and its chunks. One `docker compose up` command to run locally—link in the description." |
