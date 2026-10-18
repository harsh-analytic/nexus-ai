from uuid import uuid4

import pytest

from backend.app.models.document import Document
from backend.app.models.document_chunk import DocumentChunk
from backend.app.models.user import User
from backend.app.services.embedding_service import (
    COMPLETED,
    RETRY,
    EmbeddingService,
    EmbeddingValidationError,
    FastEmbedProvider,
)


class FakeProvider:
    def __init__(self, vectors=None, error: Exception | None = None):
        self.vectors = vectors or []
        self.error = error
        self.calls: list[list[str]] = []

    def embed(self, texts, batch_size):
        values = list(texts)
        self.calls.append(values)
        if self.error:
            raise self.error
        return self.vectors[: len(values)]


def vector() -> list[float]:
    return [0.25] * 384


async def create_chunks(db_session, contents: list[str]) -> list[DocumentChunk]:
    user = User(
        email=f"embedding-{uuid4()}@example.com",
        password_hash="hash",
    )
    db_session.add(user)
    await db_session.flush()

    document = Document(
        filename="notes.txt",
        content_type="text/plain",
        status="processed",
        extracted_text="\n".join(contents),
        owner_id=user.id,
    )
    db_session.add(document)
    await db_session.flush()

    chunks = [
        DocumentChunk(
            document_id=document.id,
            chunk_index=index,
            content=content,
        )
        for index, content in enumerate(contents)
    ]
    db_session.add_all(chunks)
    await db_session.commit()
    return chunks


def test_empty_provider_input_is_safe():
    provider = FastEmbedProvider()

    assert provider.embed([], batch_size=32) == []
    assert provider._model is None


def test_invalid_embedding_dimension_is_rejected():
    with pytest.raises(EmbeddingValidationError, match="dimension"):
        EmbeddingService._validate_vectors([[0.0] * 383], expected_count=1)


@pytest.mark.asyncio
async def test_embeddings_are_persisted_with_model_metadata(db_session):
    chunks = await create_chunks(db_session, ["first", "second"])
    provider = FakeProvider(vectors=[vector(), vector()])

    result = await EmbeddingService(db_session, provider).embed_pending_chunks(limit=10)

    assert result.succeeded == 2
    assert provider.calls == [["first", "second"]]
    for chunk in chunks:
        await db_session.refresh(chunk)
        assert chunk.embedding is not None
        assert chunk.embedding_status == COMPLETED
        assert chunk.embedding_model == "BAAI/bge-small-en-v1.5"
        assert chunk.embedding_revision == "fastembed-0.9.0"
        assert chunk.embedding_last_error is None


@pytest.mark.asyncio
async def test_provider_failure_is_recorded_for_retry(db_session):
    chunks = await create_chunks(db_session, ["will retry"])

    result = await EmbeddingService(
        db_session,
        FakeProvider(error=RuntimeError("model unavailable")),
    ).embed_pending_chunks(limit=10)

    assert result.failed == 1
    await db_session.refresh(chunks[0])
    assert chunks[0].embedding is None
    assert chunks[0].embedding_status == RETRY
    assert chunks[0].embedding_attempts == 1
    assert "model unavailable" in chunks[0].embedding_last_error
    assert chunks[0].embedding_next_retry_at is not None


@pytest.mark.asyncio
async def test_backfill_is_bounded_and_resumable(db_session):
    chunks = await create_chunks(db_session, ["first", "second"])
    service = EmbeddingService(db_session, FakeProvider(vectors=[vector(), vector()]))

    first = await service.embed_pending_chunks(limit=1)
    second = await service.embed_pending_chunks(limit=1)
    third = await service.embed_pending_chunks(limit=1)

    assert (first.succeeded, second.succeeded, third.processed) == (1, 1, 0)
    for chunk in chunks:
        await db_session.refresh(chunk)
        assert chunk.embedding_status == COMPLETED
