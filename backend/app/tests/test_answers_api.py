import pytest

from backend.app.services.generation_provider import GenerationProviderUnavailable
from backend.app.services.rag_service import RagService


async def _auth_headers(client, email="answers@example.com"):
    password = "StrongPassword123"
    registration = await client.post(
        "/auth/register",
        json={"email": email, "password": password},
    )
    assert registration.status_code == 201
    login = await client.post(
        "/auth/login",
        data={"username": email, "password": password},
    )
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [
    {"query": "   ", "top_k": 1},
    {"query": "question", "top_k": 0},
    {"query": "question", "top_k": 11},
])
async def test_answers_request_validation(client, payload):
    response = await client.post(
        "/answers",
        headers=await _auth_headers(client, f"answer-{payload['top_k']}@example.com"),
        json=payload,
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_answers_provider_unavailability_returns_safe_503(client, monkeypatch):
    async def unavailable(self, **kwargs):
        raise GenerationProviderUnavailable("connection refused")

    monkeypatch.setattr(RagService, "answer", unavailable)

    response = await client.post(
        "/answers",
        headers=await _auth_headers(client),
        json={"query": "What happened?", "top_k": 1},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Answer generation is temporarily unavailable"}
