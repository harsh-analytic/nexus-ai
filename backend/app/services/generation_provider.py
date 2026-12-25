"""Replaceable local text-generation provider interface and Ollama adapter."""

import asyncio
import json
import socket
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from backend.app.core.config import settings


class GenerationProviderUnavailable(RuntimeError):
    """Raised when a generation provider cannot safely serve a request."""


class GenerationProvider(Protocol):
    async def generate(self, *, system_prompt: str, user_prompt: str) -> str: ...


class OllamaGenerationProvider:
    """Minimal local Ollama /api/chat client using only Python's standard library."""

    def __init__(
        self,
        *,
        base_url: str = settings.generation_base_url,
        model: str = settings.generation_model,
        timeout_seconds: int = settings.generation_timeout_seconds,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        return await asyncio.to_thread(self._generate_sync, system_prompt, user_prompt)

    def _generate_sync(self, system_prompt: str, user_prompt: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": 0,
                    "num_predict": settings.generation_max_tokens,
                },
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        request = Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:  # noqa: S310
                response_body = response.read()
            parsed = json.loads(response_body)
            content = parsed["message"]["content"]
        except (
            HTTPError,
            URLError,
            TimeoutError,
            socket.timeout,
            OSError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
        ) as exc:
            raise GenerationProviderUnavailable("Local generation service is unavailable") from exc

        if not isinstance(content, str) or not content.strip():
            raise GenerationProviderUnavailable("Local generation service is unavailable")
        return content


def get_generation_provider() -> GenerationProvider:
    if settings.generation_provider == "ollama":
        return OllamaGenerationProvider()
    raise GenerationProviderUnavailable("Configured generation provider is unavailable")
