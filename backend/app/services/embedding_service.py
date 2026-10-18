"""Local embedding generation and durable retry-state persistence."""

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite

from fastembed import TextEmbedding
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import settings
from backend.app.models.document_chunk import DocumentChunk


PENDING = "pending"
RETRY = "retry"
COMPLETED = "completed"
FAILED = "failed"


class EmbeddingValidationError(ValueError):
    """Raised when a provider returns an invalid embedding payload."""


class FastEmbedProvider:
    """Lazy FastEmbed adapter so importing the API never downloads a model."""

    def __init__(self) -> None:
        self._model: TextEmbedding | None = None

    def embed(self, texts: Iterable[str], batch_size: int) -> list[list[float]]:
        values = list(texts)
        if not values:
            return []

        if self._model is None:
            self._model = TextEmbedding(
                model_name=settings.embedding_model,
                cache_dir=str(settings.embedding_model_cache_dir),
            )

        return [
            vector.tolist()
            for vector in self._model.embed(values, batch_size=batch_size)
        ]


@dataclass(frozen=True)
class EmbeddingResult:
    processed: int = 0
    succeeded: int = 0
    failed: int = 0


class EmbeddingService:
    def __init__(
        self,
        db: AsyncSession,
        provider: FastEmbedProvider | None = None,
    ) -> None:
        self.db = db
        self.provider = provider or FastEmbedProvider()

    async def embed_document_chunks(self, document_id, limit: int | None = None) -> EmbeddingResult:
        statement = self._candidate_statement().where(
            DocumentChunk.document_id == document_id,
        )
        if limit is not None:
            statement = statement.limit(limit)
        chunks = list((await self.db.execute(statement)).scalars())
        return await self._embed_chunks(chunks)

    async def embed_pending_chunks(self, limit: int) -> EmbeddingResult:
        chunks = list(
            (
                await self.db.execute(
                    self._candidate_statement()
                    .order_by(DocumentChunk.created_at, DocumentChunk.id)
                    .limit(limit)
                )
            ).scalars()
        )
        return await self._embed_chunks(chunks)

    def _candidate_statement(self):
        now = datetime.now(timezone.utc)
        return select(DocumentChunk).where(
            and_(
                DocumentChunk.embedding_status != FAILED,
                or_(
                    DocumentChunk.embedding.is_(None),
                    DocumentChunk.embedding_status == PENDING,
                    and_(
                        DocumentChunk.embedding_status == RETRY,
                        or_(
                            DocumentChunk.embedding_next_retry_at.is_(None),
                            DocumentChunk.embedding_next_retry_at <= now,
                        ),
                    ),
                    DocumentChunk.embedding_model.is_(None),
                    DocumentChunk.embedding_model != settings.embedding_model,
                    DocumentChunk.embedding_revision.is_(None),
                    DocumentChunk.embedding_revision != settings.embedding_model_revision,
                ),
            )
        )

    async def _embed_chunks(self, chunks: list[DocumentChunk]) -> EmbeddingResult:
        if not chunks:
            return EmbeddingResult()

        texts = [chunk.content.strip() for chunk in chunks]
        if any(not text for text in texts):
            return await self._mark_retry(chunks, "Chunk content is empty")

        try:
            vectors = await asyncio.to_thread(
                self.provider.embed,
                texts,
                settings.embedding_batch_size,
            )
            self._validate_vectors(vectors, len(chunks))
        except Exception as exc:
            return await self._mark_retry(chunks, self._error_message(exc))

        now = datetime.now(timezone.utc)
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk.embedding = vector
            chunk.embedding_model = settings.embedding_model
            chunk.embedding_revision = settings.embedding_model_revision
            chunk.embedding_status = COMPLETED
            chunk.embedding_last_error = None
            chunk.embedding_next_retry_at = None
            chunk.embedding_updated_at = now

        await self.db.commit()
        return EmbeddingResult(
            processed=len(chunks),
            succeeded=len(chunks),
        )

    async def _mark_retry(
        self,
        chunks: list[DocumentChunk],
        message: str,
    ) -> EmbeddingResult:
        now = datetime.now(timezone.utc)
        for chunk in chunks:
            attempts = chunk.embedding_attempts + 1
            chunk.embedding_attempts = attempts
            chunk.embedding_last_error = message[:500]
            chunk.embedding_updated_at = now
            if attempts >= settings.embedding_max_attempts:
                chunk.embedding_status = FAILED
                chunk.embedding_next_retry_at = None
            else:
                chunk.embedding_status = RETRY
                delay = settings.embedding_retry_delay_seconds * (2 ** (attempts - 1))
                chunk.embedding_next_retry_at = now + timedelta(seconds=delay)

        await self.db.commit()
        return EmbeddingResult(processed=len(chunks), failed=len(chunks))

    @staticmethod
    def _validate_vectors(vectors: list[list[float]], expected_count: int) -> None:
        if len(vectors) != expected_count:
            raise EmbeddingValidationError("Provider returned an unexpected vector count")

        for vector in vectors:
            if len(vector) != settings.embedding_dimensions:
                raise EmbeddingValidationError("Provider returned an unexpected vector dimension")
            if not all(isinstance(value, (int, float)) and isfinite(value) for value in vector):
                raise EmbeddingValidationError("Provider returned a non-finite vector value")

    @staticmethod
    def _error_message(exc: Exception) -> str:
        return f"{type(exc).__name__}: {exc}"
