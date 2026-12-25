import io
import json
from uuid import uuid4

import pytest

from backend.app.api.documents import EmbeddingService
from backend.app.api.search import SemanticSearchService
from backend.app.core.config import settings
from backend.app.services.rag_service import ABSTENTION_ANSWER, RagService
from backend.app.services.semantic_search_service import HybridSearchMatch
from backend.app.services.generation_provider import OllamaGenerationProvider


async def _register_and_login(client, email: str) -> dict[str, str]:
    password = "StrongPassword123"
    reg = await client.post("/auth/register", json={"email": email, "password": password})
    assert reg.status_code == 201
    login = await client.post("/auth/login", data={"username": email, "password": password})
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


@pytest.mark.asyncio
async def test_health_ok_and_degraded_without_leaking_errors(client, monkeypatch):
    async def ok_db():
        return 1

    monkeypatch.setattr("backend.app.main.test_database_connection", ok_db)
    response = await client.get("/health", headers={"X-Request-ID": "req-abc-123"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["models"]["embedding"] == settings.embedding_model
    assert body["models"]["generation"] == settings.generation_model
    assert response.headers["X-Request-ID"] == "req-abc-123"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "no-referrer"
    assert response.headers["Cache-Control"] == "no-store"

    async def failing_db():
        raise RuntimeError("secret-host-detail")

    monkeypatch.setattr("backend.app.main.test_database_connection", failing_db)
    bad = await client.get("/health", headers={"X-Request-ID": "invalid id with spaces!"})
    assert bad.status_code == 503
    assert "secret-host-detail" not in bad.text
    assert bad.json()["status"] == "degraded"
    assert bad.json()["database"] == "unavailable"
    assert bad.headers["X-Request-ID"] != "invalid id with spaces!"
    assert len(bad.headers["X-Request-ID"]) > 0


@pytest.mark.asyncio
async def test_owner_scoped_delete_and_chunk_counts(client, monkeypatch):
    async def noop_embed(self, document_id, limit=None):
        return None

    monkeypatch.setattr(EmbeddingService, "embed_document_chunks", noop_embed)

    owner_headers = await _register_and_login(client, "owner@example.com")
    other_headers = await _register_and_login(client, "other@example.com")

    upload = await client.post(
        "/documents/",
        headers=owner_headers,
        files={"file": ("runbook.txt", io.BytesIO(b"Restore checksums must be verified."), "text/plain")},
    )
    assert upload.status_code == 201
    created = upload.json()
    doc_id = created["id"]
    assert created["chunk_count"] >= 1
    assert created["embedded_chunk_count"] == 0

    listing = await client.get("/documents/", headers=owner_headers)
    assert listing.status_code == 200
    assert len(listing.json()) == 1
    assert listing.json()[0]["chunk_count"] >= 1

    # Another user cannot delete the owner's document.
    forbidden_delete = await client.delete(f"/documents/{doc_id}", headers=other_headers)
    assert forbidden_delete.status_code == 404

    still_there = await client.get("/documents/", headers=owner_headers)
    assert len(still_there.json()) == 1

    # Owner deletes document cleanly.
    deleted = await client.delete(f"/documents/{doc_id}", headers=owner_headers)
    assert deleted.status_code == 204

    gone = await client.get(f"/documents/{doc_id}", headers=owner_headers)
    assert gone.status_code == 404


@pytest.mark.asyncio
async def test_hybrid_search_endpoint_returns_scores_and_matched_by(client, monkeypatch):
    sample_match = HybridSearchMatch(
        document_id=uuid4(),
        filename="policy.txt",
        chunk_id=uuid4(),
        chunk_text="Managers approve elevated access resets.",
        rrf_score=2 / 61,
        semantic_distance=0.18,
        keyword_rank=0.42,
    )

    async def fake_hybrid(self, **kwargs):
        return [sample_match]

    monkeypatch.setattr(SemanticSearchService, "search_hybrid", fake_hybrid)
    headers = await _register_and_login(client, "hybrid@example.com")
    response = await client.post(
        "/search/hybrid",
        headers=headers,
        json={"query": "elevated access reset", "top_k": 5},
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 1
    assert results[0]["matched_by"] == ["semantic", "keyword"]
    assert results[0]["semantic_distance"] == pytest.approx(0.18)
    assert results[0]["keyword_rank"] == pytest.approx(0.42)
    assert results[0]["rrf_score"] == pytest.approx(2 / 61)


class _FakeRetrieval:
    def __init__(self, matches):
        self.matches = matches

    async def search_hybrid(self, **kwargs):
        return self.matches


class _FakeGenerator:
    def __init__(self, response: str):
        self.response = response
        self.calls = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


@pytest.mark.asyncio
async def test_rag_evidence_gate_abstains_without_calling_llm():
    weak_match = HybridSearchMatch(
        document_id=uuid4(),
        filename="ops.txt",
        chunk_id=uuid4(),
        chunk_text="Unrelated text.",
        rrf_score=1 / 61,
        semantic_distance=0.9,
        keyword_rank=None,
    )
    generator = _FakeGenerator('{"status":"answered","answer":"Nope","citation_chunk_ids":["S1"]}')
    result = await RagService(
        None,
        retrieval_service=_FakeRetrieval([weak_match]),
        generation_provider=generator,
        max_semantic_distance=0.45,
    ).answer(owner_id=uuid4(), query="World Cup winner?", top_k=3)

    assert result.abstained is True
    assert result.abstention_reason == "low_relevance"
    assert result.answer == ABSTENTION_ANSWER
    assert len(result.sources) == 1
    assert generator.calls == []


@pytest.mark.asyncio
async def test_rag_lexical_match_bypasses_distance_gate_and_supports_label_citations():
    match = HybridSearchMatch(
        document_id=uuid4(),
        filename="ops.txt",
        chunk_id=uuid4(),
        chunk_text="Sev1 incidents require paging the on-call lead immediately.",
        rrf_score=1 / 61,
        semantic_distance=0.9,
        keyword_rank=0.25,
    )
    generator = _FakeGenerator(
        json.dumps(
            {
                "status": "answered",
                "answer": "Page the on-call lead immediately [S1] [S9].",
                "citation_chunk_ids": ["S1"],
            }
        )
    )
    result = await RagService(
        None,
        retrieval_service=_FakeRetrieval([match]),
        generation_provider=generator,
        max_semantic_distance=0.45,
    ).answer(owner_id=uuid4(), query="Who to page for Sev1?", top_k=3)

    assert result.abstained is False
    assert result.abstention_reason is None
    assert "[S1]" in result.answer
    assert "[S9]" not in result.answer
    assert len(result.citations) == 1
    assert result.citations[0].label == "S1"
    assert result.citations[0].chunk_id == match.chunk_id
    assert len(generator.calls) == 1


@pytest.mark.asyncio
async def test_rag_abstention_reasons_cover_all_validation_paths():
    match = HybridSearchMatch(
        document_id=uuid4(),
        filename="ops.txt",
        chunk_id=uuid4(),
        chunk_text="Evidence text.",
        rrf_score=1 / 61,
    )

    empty = await RagService(
        None,
        retrieval_service=_FakeRetrieval([]),
        generation_provider=_FakeGenerator("{}"),
    ).answer(owner_id=uuid4(), query="q", top_k=1)
    assert empty.abstention_reason == "no_evidence"

    invalid_json = await RagService(
        None,
        retrieval_service=_FakeRetrieval([match]),
        generation_provider=_FakeGenerator("not-json"),
    ).answer(owner_id=uuid4(), query="q", top_k=1)
    assert invalid_json.abstention_reason == "invalid_model_output"
    assert len(invalid_json.sources) == 1

    insufficient = await RagService(
        None,
        retrieval_service=_FakeRetrieval([match]),
        generation_provider=_FakeGenerator(
            json.dumps({"status": "insufficient", "answer": "", "citation_chunk_ids": []})
        ),
    ).answer(owner_id=uuid4(), query="q", top_k=1)
    assert insufficient.abstention_reason == "model_insufficient"
    assert len(insufficient.sources) == 1

    invalid_cite = await RagService(
        None,
        retrieval_service=_FakeRetrieval([match]),
        generation_provider=_FakeGenerator(
            json.dumps(
                {
                    "status": "answered",
                    "answer": "Claim.",
                    "citation_chunk_ids": [str(uuid4())],
                }
            )
        ),
    ).answer(owner_id=uuid4(), query="q", top_k=1)
    assert invalid_cite.abstention_reason == "invalid_citation"
    assert len(invalid_cite.sources) == 1

    no_cite = await RagService(
        None,
        retrieval_service=_FakeRetrieval([match]),
        generation_provider=_FakeGenerator(
            json.dumps({"status": "answered", "answer": "Claim.", "citation_chunk_ids": []})
        ),
    ).answer(owner_id=uuid4(), query="q", top_k=1)
    assert no_cite.abstention_reason == "no_citations"
    assert len(no_cite.sources) == 1


def test_ollama_payload_includes_num_predict(monkeypatch):
    captured = {}

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"message": {"content": "{}"}}).encode("utf-8")

    def fake_urlopen(request, timeout=None):
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return _FakeResponse()

    monkeypatch.setattr("backend.app.services.generation_provider.urlopen", fake_urlopen)
    content = OllamaGenerationProvider()._generate_sync("system", "user")
    assert content == "{}"
    assert captured["payload"]["options"]["num_predict"] == settings.generation_max_tokens
    assert captured["payload"]["options"]["temperature"] == 0
