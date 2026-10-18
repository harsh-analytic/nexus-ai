
import pytest


@pytest.mark.asyncio
async def test_register_user(client):
    response = await client.post(
        "/auth/register",
        json={
            "email": "analyst@example.com",
            "password": "StrongPassword123",
        },
    )

    assert response.status_code == 201

    data = response.json()
    assert data["email"] == "analyst@example.com"
    assert data["role"] == "analyst"
    assert "password_hash" not in data
    assert "password" not in data


@pytest.mark.asyncio
async def test_duplicate_registration_rejected(client):
    payload = {
        "email": "analyst@example.com",
        "password": "StrongPassword123",
    }

    first = await client.post("/auth/register", json=payload)
    second = await client.post("/auth/register", json=payload)

    assert first.status_code == 201
    assert second.status_code == 409


@pytest.mark.asyncio
async def test_login_returns_access_token(client):
    await client.post(
        "/auth/register",
        json={
            "email": "analyst@example.com",
            "password": "StrongPassword123",
        },
    )

    response = await client.post(
        "/auth/login",
        data={
            "username": "analyst@example.com",
            "password": "StrongPassword123",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["token_type"] == "bearer"
    assert isinstance(data["access_token"], str)
    assert len(data["access_token"]) > 0


@pytest.mark.asyncio
async def test_login_rejects_wrong_password(client):
    await client.post(
        "/auth/register",
        json={
            "email": "analyst@example.com",
            "password": "StrongPassword123",
        },
    )

    response = await client.post(
        "/auth/login",
        data={
            "username": "analyst@example.com",
            "password": "WrongPassword123",
        },
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_me_requires_authentication(client):
    response = await client.get("/auth/me")

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_analyst_cannot_access_admin_endpoint(client):
    await client.post(
        "/auth/register",
        json={
            "email": "analyst@example.com",
            "password": "StrongPassword123",
        },
    )

    login_response = await client.post(
        "/auth/login",
        data={
            "username": "analyst@example.com",
            "password": "StrongPassword123",
        },
    )

    token = login_response.json()["access_token"]

    response = await client.get(
        "/auth/admin-check",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 403
