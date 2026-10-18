# NEXUS

## Local embedding model

NEXUS uses FastEmbed with `BAAI/bge-small-en-v1.5` for local 384-dimensional
embeddings. The first successful embedding attempt downloads the model into the
explicit cache directory configured by `EMBEDDING_MODEL_CACHE_DIR` (default:
`.nexus-model-cache/`). The cache is gitignored.

Deployments that must operate offline should pre-populate that directory during
image or machine provisioning, then set `HF_HUB_OFFLINE=1`. If the model is not
available locally while offline, uploads still succeed; the affected chunks stay
in retryable embedding state for the backfill command.

## Local grounded answers

NEXUS generates grounded answers through a local Ollama service. The configured
model is the official `qwen3:4b-instruct` tag (a 2.5 GB download). Install
[Ollama for Windows](https://ollama.com/download/windows), then pull and serve
the model:

```powershell
ollama pull qwen3:4b-instruct
ollama serve
```

Start NEXUS after Ollama is running:

```powershell
uv run fastapi dev backend/app/main.py
```

`POST /answers` only sends
owner-scoped retrieved excerpts to the configured local Ollama URL
(`http://127.0.0.1:11434` by default); it returns an explicit abstention when
retrieval or model citations are insufficient. Configure the provider, model,
base URL, timeout, retrieval bound, and context budget with the corresponding
`GENERATION_*` and `RAG_*` environment variables. No hosted-provider key is
configured or required.

## Synthetic RAG evaluation

The version-controlled `rag_eval_v1` dataset contains only synthetic passages
and fixed relevance labels. Recall@K is the number of answerable questions
with at least one expected passage in the top K, divided by all answerable
evaluated questions.

The default command is an **in-memory approximation**: it uses in-memory
cosine distance and token-overlap keyword ranking. It does not measure the
production PostgreSQL full-text path. To measure production retrieval, use
`--postgres` with `POSTGRES_INTEGRATION_DATABASE_URL` configured for the
dedicated disposable `nexus_test` database at `127.0.0.1:5434`. This mode
validates that exact target and the full-text migration, then compares the
production `SemanticSearchService.search()` and `search_hybrid()` methods on
the same synthetic passages, queries, and labels. It has no automatic fallback
to the in-memory approximation. The temporary synthetic owner, documents, and
chunks are explicitly deleted after evaluation; it does not drop tables or
change Alembic state.

Both modes report semantic-only and hybrid Recall@K side by side. The
in-memory mode also runs deterministic citation-integrity and
insufficient-evidence abstention checks. Evaluation does not measure answer
quality or faithfulness.

```powershell
uv run --no-sync python -m backend.app.scripts.evaluate_rag --top-k 3 --output rag-eval-report.json
```

The default command prints a concise summary and writes a machine-readable JSON
report. For database-backed results, add `--postgres` and provide the
integration URL only in the process environment; the command never falls back
to the approximation when that URL is missing or invalid.
