import json
from urllib.error import HTTPError, URLError

import pytest

from backend.app.core.config import Settings, settings
from backend.app.services.generation_provider import (
    GeminiGenerationProvider,
    GenerationProviderUnavailable,
    GroqGenerationProvider,
    OllamaGenerationProvider,
    get_generation_provider,
)


@pytest.mark.parametrize(
    "error",
    [
        URLError("connection refused"),
        TimeoutError("timed out"),
        HTTPError("http://127.0.0.1:11434/api/chat", 404, "missing model", None, None),
    ],
)
def test_ollama_adapter_hides_connection_timeout_and_missing_model_errors(monkeypatch, error):
    def raise_error(*args, **kwargs):
        raise error

    monkeypatch.setattr(
        "backend.app.services.generation_provider.urlopen",
        raise_error,
    )

    with pytest.raises(GenerationProviderUnavailable, match="Local generation service is unavailable"):
        OllamaGenerationProvider()._generate_sync("system", "question")


def test_gemini_adapter_sends_header_key_and_parses_json(monkeypatch):
    captured = {}

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {"candidates": [{"content": {"parts": [{"text": '{"status":"answered"}'}]}}]}
            ).encode("utf-8")

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeResponse()

    monkeypatch.setattr("backend.app.services.generation_provider.urlopen", fake_urlopen)
    out = GeminiGenerationProvider(api_key="test-gemini-key", model="gemini-2.5-flash")._generate_sync(
        "sys", "usr"
    )
    assert out == '{"status":"answered"}'
    assert "test-gemini-key" not in captured["url"]
    assert captured["headers"].get("X-goog-api-key") == "test-gemini-key"
    assert captured["body"]["generationConfig"]["responseMimeType"] == "application/json"


def test_groq_adapter_sends_bearer_token_and_parses_json(monkeypatch):
    captured = {}

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": '{"status":"insufficient"}'}}]}
            ).encode("utf-8")

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeResponse()

    monkeypatch.setattr("backend.app.services.generation_provider.urlopen", fake_urlopen)
    out = GroqGenerationProvider(api_key="test-groq-key", model="llama-3.1-8b-instant")._generate_sync(
        "sys", "usr"
    )
    assert out == '{"status":"insufficient"}'
    assert captured["url"].endswith("/chat/completions")
    assert captured["headers"].get("Authorization") == "Bearer test-groq-key"
    assert captured["body"]["response_format"] == {"type": "json_object"}


def test_hosted_providers_require_api_key():
    with pytest.raises(GenerationProviderUnavailable):
        GeminiGenerationProvider(api_key="")._generate_sync("sys", "usr")
    with pytest.raises(GenerationProviderUnavailable):
        GroqGenerationProvider(api_key="")._generate_sync("sys", "usr")


def test_get_generation_provider_switches_via_llm_provider(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", None)
    monkeypatch.setattr(settings, "generation_provider", "ollama")
    assert isinstance(get_generation_provider(), OllamaGenerationProvider)

    monkeypatch.setattr(settings, "llm_provider", "gemini")
    assert isinstance(get_generation_provider(), GeminiGenerationProvider)

    monkeypatch.setattr(settings, "llm_provider", "groq")
    assert isinstance(get_generation_provider(), GroqGenerationProvider)


def test_database_url_normalizes_managed_postgres_scheme():
    cfg = Settings(
        database_url="postgresql://user:pass@host:5432/nexus",
        jwt_secret_key="test-secret",
    )
    assert cfg.database_url == "postgresql+asyncpg://user:pass@host:5432/nexus"
    cfg_short = Settings(
        database_url="postgres://user:pass@host:5432/nexus",
        jwt_secret_key="test-secret",
    )
    assert cfg_short.database_url == "postgresql+asyncpg://user:pass@host:5432/nexus"
    cfg_neon = Settings(
        database_url="postgresql://user:pass@ep-demo.us-west-2.aws.neon.tech/neondb?sslmode=require&channel_binding=require",
        jwt_secret_key="test-secret",
    )
    assert cfg_neon.database_url == "postgresql+asyncpg://user:pass@ep-demo.us-west-2.aws.neon.tech/neondb?ssl=require"


def test_database_engine_uses_neon_resilient_pooling():
    from backend.app.db import database

    assert database.engine.pool._pre_ping is True
    assert database.engine.pool._recycle == 300
