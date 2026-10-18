import pytest

from backend.app.services.embedding_service import EmbeddingService


@pytest.mark.asyncio
async def test_upload_survives_post_commit_embedding_failure(client, monkeypatch):
    async def fail_embedding(*args, **kwargs):
        raise RuntimeError("local model unavailable")

    monkeypatch.setattr(EmbeddingService, "embed_document_chunks", fail_embedding)

    registration = await client.post(
        "/auth/register",
        json={"email": "owner@example.com", "password": "StrongPassword123"},
    )
    assert registration.status_code == 201

    login = await client.post(
        "/auth/login",
        data={"username": "owner@example.com", "password": "StrongPassword123"},
    )
    token = login.json()["access_token"]

    response = await client.post(
        "/documents/",
        files={"file": ("notes.txt", b"A committed document.", "text/plain")},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 201
    documents = await client.get(
        "/documents/",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert len(documents.json()) == 1
