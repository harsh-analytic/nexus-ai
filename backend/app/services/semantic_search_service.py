"""Owner-scoped semantic chunk retrieval backed by pgvector cosine distance."""

import asyncio
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import settings
from backend.app.models.document import Document
from backend.app.models.document_chunk import DocumentChunk
from backend.app.services.embedding_service import (
    COMPLETED,
    EmbeddingService,
    FastEmbedProvider,
)


@dataclass(frozen=True)
class SemanticSearchMatch:
    document_id: UUID
    filename: str
    chunk_id: UUID
    chunk_text: str
    cosine_distance: float


class SemanticSearchService:
    def __init__(
        self,
        db: AsyncSession,
        provider: FastEmbedProvider | None = None,
    ) -> None:
        self.db = db
        self.provider = provider or FastEmbedProvider()

    async def search(
        self,
        *,
        owner_id: UUID,
        query: str,
        top_k: int,
    ) -> list[SemanticSearchMatch]:
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("query must not be blank")

        vectors = await asyncio.to_thread(
            self.provider.embed,
            [cleaned_query],
            settings.embedding_batch_size,
        )
        EmbeddingService._validate_vectors(vectors, expected_count=1)
        query_vector = vectors[0]
        cosine_distance = DocumentChunk.embedding.cosine_distance(query_vector).label(
            "cosine_distance",
        )
        statement = (
            select(
                DocumentChunk.document_id,
                Document.filename,
                DocumentChunk.id,
                DocumentChunk.content,
                cosine_distance,
            )
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                Document.owner_id == owner_id,
                DocumentChunk.embedding.is_not(None),
                DocumentChunk.embedding_status == COMPLETED,
                DocumentChunk.embedding_model == settings.embedding_model,
                DocumentChunk.embedding_revision == settings.embedding_model_revision,
            )
            .order_by(cosine_distance, DocumentChunk.id)
            .limit(top_k)
        )
        rows = (await self.db.execute(statement)).all()
        return [
            SemanticSearchMatch(
                document_id=row.document_id,
                filename=row.filename,
                chunk_id=row.id,
                chunk_text=row.content,
                cosine_distance=float(row.cosine_distance),
            )
            for row in rows
        ]
