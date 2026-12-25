"""Replaceable text-generation provider interface with local Ollama and hosted Gemini/Groq adapters."""

import asyncio
import json
import logging
import socket
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from backend.app.core.config import settings

logger = logging.getLogger("nexus.generation")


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


class GeminiGenerationProvider:
    """Hosted Google Gemini generateContent adapter using Python's standard library."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout_seconds: int | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.gemini_api_key) or ""
        self.model = model or settings.gemini_model
        self.base_url = (base_url or settings.gemini_base_url).rstrip("/")
        self.timeout_seconds = timeout_seconds or settings.generation_timeout_seconds

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        return await asyncio.to_thread(self._generate_sync, system_prompt, user_prompt)

    def _generate_sync(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key.strip():
            raise GenerationProviderUnavailable("Hosted generation service is unavailable")

        payload = json.dumps(
            {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0,
                    "maxOutputTokens": settings.generation_max_tokens,
                    "responseMimeType": "application/json",
                },
            }
        ).encode("utf-8")
        request = Request(
            f"{self.base_url}/models/{self.model}:generateContent",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "nexus-api/1.0",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:  # noqa: S310
                response_body = response.read()
            parsed = json.loads(response_body)
            content = parsed["candidates"][0]["content"]["parts"][0]["text"]
        except HTTPError as exc:
            logger.warning("gemini_http_error status=%s model=%s", exc.code, self.model)
            raise GenerationProviderUnavailable("Hosted generation service is unavailable") from exc
        except (
            URLError,
            TimeoutError,
            socket.timeout,
            OSError,
            json.JSONDecodeError,
            KeyError,
            IndexError,
            TypeError,
        ) as exc:
            logger.warning("gemini_error type=%s model=%s", type(exc).__name__, self.model)
            raise GenerationProviderUnavailable("Hosted generation service is unavailable") from exc

        if not isinstance(content, str) or not content.strip():
            raise GenerationProviderUnavailable("Hosted generation service is unavailable")
        return content


class GroqGenerationProvider:
    """Hosted Groq OpenAI-compatible chat completions adapter using Python's standard library."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout_seconds: int | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.groq_api_key) or ""
        self.model = model or settings.groq_model
        self.base_url = (base_url or settings.groq_base_url).rstrip("/")
        self.timeout_seconds = timeout_seconds or settings.generation_timeout_seconds

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        return await asyncio.to_thread(self._generate_sync, system_prompt, user_prompt)

    def _generate_sync(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key.strip():
            raise GenerationProviderUnavailable("Hosted generation service is unavailable")

        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0,
                "max_tokens": settings.generation_max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        request = Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "nexus-api/1.0",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:  # noqa: S310
                response_body = response.read()
            parsed = json.loads(response_body)
            content = parsed["choices"][0]["message"]["content"]
        except HTTPError as exc:
            err_code = "unknown"
            try:
                err_body = json.loads(exc.read().decode("utf-8", errors="ignore"))
                err_code = str((err_body.get("error") or {}).get("code") or "unknown")
            except Exception:
                pass
            logger.warning("groq_http_error status=%s code=%s model=%s", exc.code, err_code, self.model)
            raise GenerationProviderUnavailable("Hosted generation service is unavailable") from exc
        except (
            URLError,
            TimeoutError,
            socket.timeout,
            OSError,
            json.JSONDecodeError,
            KeyError,
            IndexError,
            TypeError,
        ) as exc:
            logger.warning("groq_error type=%s model=%s", type(exc).__name__, self.model)
            raise GenerationProviderUnavailable("Hosted generation service is unavailable") from exc

        if not isinstance(content, str) or not content.strip():
            raise GenerationProviderUnavailable("Hosted generation service is unavailable")
        return content


def get_generation_provider() -> GenerationProvider:
    provider = settings.active_llm_provider
    if provider == "ollama":
        return OllamaGenerationProvider()
    if provider == "gemini":
        return GeminiGenerationProvider()
    if provider == "groq":
        return GroqGenerationProvider()
    raise GenerationProviderUnavailable("Configured generation provider is unavailable")
