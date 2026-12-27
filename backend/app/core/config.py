from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _normalize_asyncpg_query(url: str) -> str:
    parts = urlsplit(url)
    cleaned: list[tuple[str, str]] = []
    has_ssl = False
    for key, val in parse_qsl(parts.query, keep_blank_values=True):
        lk = key.lower()
        if lk == "channel_binding":
            continue
        if lk == "sslmode":
            if val.lower() in {"require", "verify-full", "verify-ca", "prefer"}:
                cleaned.append(("ssl", "require"))
                has_ssl = True
            elif val.lower() == "disable":
                cleaned.append(("ssl", "disable"))
                has_ssl = True
            continue
        if lk == "ssl":
            has_ssl = True
        cleaned.append((key, val))
    if not has_ssl and "neon.tech" in (parts.hostname or ""):
        cleaned.append(("ssl", "require"))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(cleaned), parts.fragment))


class Settings(BaseSettings):
    database_url: str
    database_echo: bool = False
    jwt_secret_key: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    cors_origins: str = (
        "http://localhost:3000,http://127.0.0.1:3000,"
        "http://localhost:5173,http://127.0.0.1:5173"
    )
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_model_revision: str = "fastembed-0.9.0"
    embedding_dimensions: int = 384
    embedding_model_cache_dir: Path = Field(
        default=Path(".nexus-model-cache"),
    )
    embedding_batch_size: int = 32
    embedding_retry_delay_seconds: int = 300
    embedding_max_attempts: int = 5
    llm_provider: str | None = None
    generation_provider: str = "ollama"
    generation_model: str = "qwen3:4b-instruct"
    generation_base_url: str = "http://127.0.0.1:11434"
    generation_timeout_seconds: int = 60
    generation_max_tokens: int = 512
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    rag_default_top_k: int = 5
    rag_max_top_k: int = 10
    rag_context_char_budget: int = 12_000
    rag_max_semantic_distance: float = 0.45
    rag_max_answer_chars: int = 4_000

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    @field_validator("database_url")
    @classmethod
    def normalize_async_database_url(cls, value: str) -> str:
        url = value.strip()
        # Managed Postgres platforms (Render/Neon) inject postgres:// or postgresql://.
        if url.startswith("postgres://"):
            url = "postgresql+asyncpg://" + url[len("postgres://") :]
        elif url.startswith("postgresql://"):
            url = "postgresql+asyncpg://" + url[len("postgresql://") :]
        if url.startswith("postgresql+asyncpg://"):
            return _normalize_asyncpg_query(url)
        return url

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def active_llm_provider(self) -> str:
        return (self.llm_provider or self.generation_provider).strip().lower()

    @property
    def active_generation_model(self) -> str:
        provider = self.active_llm_provider
        if provider == "gemini":
            return self.gemini_model
        if provider == "groq":
            return self.groq_model
        return self.generation_model


settings = Settings()
