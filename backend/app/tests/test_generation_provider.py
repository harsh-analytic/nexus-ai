from urllib.error import HTTPError, URLError

import pytest

from backend.app.services.generation_provider import (
    GenerationProviderUnavailable,
    OllamaGenerationProvider,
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
