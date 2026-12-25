"""Owner-scoped semantic chunk retrieval backed by pgvector cosine distance."""

import asyncio
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import func, literal_column, select
from sqlalchemy.dialects.postgresql import TSVECTOR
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


@dataclass(frozen=True)
class KeywordSearchMatch:
    document_id: UUID
    filename: str
    chunk_id: UUID
    chunk_text: str
    rank: float


@dataclass(frozen=True)
class HybridSearchMatch:
    document_id: UUID
    filename: str
    chunk_id: UUID
    chunk_text: str
    rrf_score: float
    semantic_distance: float | None = None
    keyword_rank: float | None = None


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

    async def search_keyword(
        self,
        *,
        owner_id: UUID,
        query: str,
    ) -> list[KeywordSearchMatch]:
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("query must not be blank")

        content_tsv = literal_column(
            "document_chunks.content_tsv",
            type_=TSVECTOR(),
        )
        tsquery = func.plainto_tsquery("english", cleaned_query)
        rank = func.ts_rank_cd(content_tsv, tsquery).label("rank")
        statement = (
            select(
                DocumentChunk.document_id,
                Document.filename,
                DocumentChunk.id,
                DocumentChunk.content,
                rank,
            )
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                Document.owner_id == owner_id,
                content_tsv.op("@@")(tsquery),
            )
            .order_by(rank.desc(), DocumentChunk.id.asc())
            .limit(20)
        )
        rows = (await self.db.execute(statement)).all()
        return [
            KeywordSearchMatch(
                document_id=row.document_id,
                filename=row.filename,
                chunk_id=row.id,
                chunk_text=row.content,
                rank=float(row.rank),
            )
            for row in rows
        ]

    async def search_hybrid(
        self,
        *,
        owner_id: UUID,
        query: str,
        top_k: int = 5,
    ) -> list[HybridSearchMatch]:
        semantic_matches = await self.search(
            owner_id=owner_id,
            query=query,
            top_k=20,
        )
        keyword_matches = await self.search_keyword(
            owner_id=owner_id,
            query=query,
        )

        fused: dict[UUID, tuple[SemanticSearchMatch | KeywordSearchMatch, float]] = {}
        semantic_distances: dict[UUID, float] = {}
        keyword_ranks: dict[UUID, float] = {}

        for position, match in enumerate(semantic_matches, start=1):
            previous = fused.get(match.chunk_id)
            score = 1 / (60 + position)
            semantic_distances[match.chunk_id] = match.cosine_distance
            fused[match.chunk_id] = (
                match,
                score + (previous[1] if previous is not None else 0.0),
            )

        for position, match in enumerate(keyword_matches, start=1):
            previous = fused.get(match.chunk_id)
            score = 1 / (60 + position)
            keyword_ranks[match.chunk_id] = match.rank
            fused[match.chunk_id] = (
                match,
                score + (previous[1] if previous is not None else 0.0),
            )

        ranked = sorted(
            fused.values(),
            key=lambda item: (-item[1], item[0].chunk_id),
        )
        return [
            HybridSearchMatch(
                document_id=match.document_id,
                filename=match.filename,
                chunk_id=match.chunk_id,
                chunk_text=match.chunk_text,
                rrf_score=score,
                semantic_distance=semantic_distances.get(match.chunk_id),
                keyword_rank=keyword_ranks.get(match.chunk_id),
            )
            for match, score in ranked[:top_k]
        ]
