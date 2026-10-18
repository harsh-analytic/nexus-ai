import pytest

from backend.app.api.search import SemanticSearchService


async def _auth_headers(client, email: str = "searcher@example.com") -> dict[str, str]:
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
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


@pytest.mark.asyncio
async def test_semantic_search_rejects_blank_query(client):
    response = await client.post(
        "/search/semantic",
        headers=await _auth_headers(client),
        json={"query": "   ", "top_k": 5},
    )

    assert response.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("top_k", [0, 21])
async def test_semantic_search_rejects_out_of_range_top_k(client, top_k):
    response = await client.post(
        "/search/semantic",
        headers=await _auth_headers(client, f"searcher-{top_k}@example.com"),
        json={"query": "incident response", "top_k": top_k},
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_semantic_search_returns_empty_results(client, monkeypatch):
    async def no_matches(self, **kwargs):
        return []

    monkeypatch.setattr(SemanticSearchService, "search", no_matches)

    response = await client.post(
        "/search/semantic",
        headers=await _auth_headers(client),
        json={"query": "incident response", "top_k": 5},
    )

    assert response.status_code == 200
    assert response.json() == {"results": []}
