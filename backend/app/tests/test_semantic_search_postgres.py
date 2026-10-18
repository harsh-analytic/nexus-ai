"""Real pgvector coverage; only runs against an explicitly supplied disposable database."""

import os
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.app.core.config import settings
from backend.app.db.database import Base
from backend.app.models.document import Document
from backend.app.models.document_chunk import DocumentChunk
from backend.app.models.user import User
from backend.app.services.embedding_service import COMPLETED
from backend.app.services.semantic_search_service import SemanticSearchService


POSTGRES_INTEGRATION_DATABASE_URL = os.getenv("POSTGRES_INTEGRATION_DATABASE_URL")
is_disposable_database = bool(
    POSTGRES_INTEGRATION_DATABASE_URL
    and (make_url(POSTGRES_INTEGRATION_DATABASE_URL).database or "").endswith("_test")
)
pytestmark = pytest.mark.skipif(
    not is_disposable_database,
    reason=(
        "set POSTGRES_INTEGRATION_DATABASE_URL to a disposable database ending in "
        "'_test' to run pgvector integration tests"
    ),
)


def _vector(first: float, second: float) -> list[float]:
    return [first, second] + [0.0] * (settings.embedding_dimensions - 2)


class FakeProvider:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector

    def embed(self, texts, batch_size: int) -> list[list[float]]:
        return [self.vector for _ in texts]


async def _add_chunk(session, owner: User, filename: str, content: str, vector):
    document = Document(
        filename=filename,
        content_type="text/plain",
        status="processed",
        extracted_text=content,
        owner_id=owner.id,
    )
    session.add(document)
    await session.flush()
    chunk = DocumentChunk(
        document_id=document.id,
        chunk_index=0,
        content=content,
        embedding=vector,
        embedding_model=settings.embedding_model,
        embedding_revision=settings.embedding_model_revision,
        embedding_status=COMPLETED,
    )
    session.add(chunk)
    return chunk


@pytest.mark.asyncio
async def test_pgvector_semantic_search_ranks_owner_chunks_and_excludes_other_users():
    engine = create_async_engine(POSTGRES_INTEGRATION_DATABASE_URL)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with engine.begin() as connection:
            await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await connection.run_sync(Base.metadata.drop_all)
            await connection.run_sync(Base.metadata.create_all)

        async with session_factory() as session:
            owner = User(
                id=uuid4(),
                email=f"owner-{uuid4()}@example.com",
                password_hash="hash",
            )
            other_user = User(
                id=uuid4(),
                email=f"other-{uuid4()}@example.com",
                password_hash="hash",
            )
            session.add_all([owner, other_user])
            await session.flush()

            nearest = await _add_chunk(
                session, owner, "nearest.txt", "nearest owner chunk", _vector(1.0, 0.0),
            )
            second = await _add_chunk(
                session, owner, "second.txt", "second owner chunk", _vector(0.0, 1.0),
            )
            excluded = await _add_chunk(
                session, other_user, "private.txt", "other user chunk", _vector(1.0, 0.0),
            )
            missing_embedding_document = Document(
                filename="missing.txt",
                content_type="text/plain",
                status="processed",
                extracted_text="missing embedding",
                owner_id=owner.id,
            )
            session.add(missing_embedding_document)
            await session.flush()
            session.add(
                DocumentChunk(
                    document_id=missing_embedding_document.id,
                    chunk_index=0,
                    content="missing embedding",
                )
            )
            await session.commit()

            matches = await SemanticSearchService(
                session,
                FakeProvider(_vector(1.0, 0.0)),
            ).search(owner_id=owner.id, query="owner search", top_k=5)

        assert [match.chunk_id for match in matches] == [nearest.id, second.id]
        assert excluded.id not in {match.chunk_id for match in matches}
        assert matches[0].filename == "nearest.txt"
        assert matches[0].cosine_distance < matches[1].cosine_distance
    finally:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.drop_all)
        await engine.dispose()
