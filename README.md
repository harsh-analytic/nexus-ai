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

The version-controlled `rag_eval_v1` dataset contains only synthetic passages;
it does not access uploaded documents, PostgreSQL, or Ollama. It measures
retrieval Recall@K: the number of answerable questions with at least one
expected passage in the top K, divided by all answerable evaluated questions.
It also runs deterministic citation-integrity and insufficient-evidence
abstention checks. It does not measure answer quality or faithfulness.

```powershell
uv run --no-sync python -m backend.app.scripts.evaluate_rag --top-k 3 --output rag-eval-report.json
```

The command prints a concise summary and writes a machine-readable JSON report.
