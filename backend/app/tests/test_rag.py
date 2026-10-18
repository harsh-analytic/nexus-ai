import json
from uuid import uuid4

import pytest

from backend.app.services.generation_provider import GenerationProviderUnavailable
from backend.app.services.rag_service import ABSTENTION_ANSWER, RagService
from backend.app.services.semantic_search_service import SemanticSearchMatch


class FakeRetrievalService:
    def __init__(self, matches):
        self.matches = matches
        self.calls = []

    async def search(self, **kwargs):
        self.calls.append(kwargs)
        return self.matches


class FakeGenerationProvider:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def _match(text="grounded evidence"):
    return SemanticSearchMatch(
        document_id=uuid4(),
        filename="operations.txt",
        chunk_id=uuid4(),
        chunk_text=text,
        cosine_distance=0.1,
    )


@pytest.mark.asyncio
async def test_rag_returns_only_valid_retrieved_citations_and_forwards_owner_id():
    owner_id = uuid4()
    match = _match()
    retrieval = FakeRetrievalService([match])
    generator = FakeGenerationProvider(
        json.dumps(
            {
                "status": "answered",
                "answer": "The evidence supports this answer.",
                "citation_chunk_ids": [str(match.chunk_id)],
            }
        )
    )

    result = await RagService(
        None,
        retrieval_service=retrieval,
        generation_provider=generator,
    ).answer(owner_id=owner_id, query="What happened?", top_k=3)

    assert retrieval.calls == [
        {"owner_id": owner_id, "query": "What happened?", "top_k": 3}
    ]
    assert result.abstained is False
    assert result.citations[0].document_id == match.document_id
    assert result.citations[0].filename == "operations.txt"
    assert result.citations[0].chunk_id == match.chunk_id


@pytest.mark.asyncio
async def test_rag_abstains_for_fabricated_or_malformed_citations():
    match = _match()
    for response in (
        json.dumps(
            {
                "status": "answered",
                "answer": "Unsupported.",
                "citation_chunk_ids": [str(uuid4())],
            }
        ),
        "not JSON",
    ):
        result = await RagService(
            None,
            retrieval_service=FakeRetrievalService([match]),
            generation_provider=FakeGenerationProvider(response),
        ).answer(owner_id=uuid4(), query="Question", top_k=1)

        assert result.answer == ABSTENTION_ANSWER
        assert result.abstained is True
        assert result.citations == []


@pytest.mark.asyncio
async def test_rag_abstains_for_insufficient_or_empty_retrieval_without_generation():
    match = _match()
    insufficient_generator = FakeGenerationProvider(
        json.dumps(
            {
                "status": "insufficient",
                "answer": "",
                "citation_chunk_ids": [],
            }
        )
    )
    insufficient = await RagService(
        None,
        retrieval_service=FakeRetrievalService([match]),
        generation_provider=insufficient_generator,
    ).answer(owner_id=uuid4(), query="Question", top_k=1)
    empty_generator = FakeGenerationProvider()
    empty = await RagService(
        None,
        retrieval_service=FakeRetrievalService([]),
        generation_provider=empty_generator,
    ).answer(owner_id=uuid4(), query="Question", top_k=1)

    assert insufficient.abstained is True
    assert empty.abstained is True
    assert empty_generator.calls == []


@pytest.mark.asyncio
async def test_rag_bounded_context_truncates_source_text():
    full_text = "x" * 1_000
    match = _match(full_text)
    generator = FakeGenerationProvider(
        json.dumps(
            {
                "status": "answered",
                "answer": "Supported.",
                "citation_chunk_ids": [str(match.chunk_id)],
            }
        )
    )
    service = RagService(
        None,
        retrieval_service=FakeRetrievalService([match]),
        generation_provider=generator,
        context_char_budget=150,
    )

    result = await service.answer(owner_id=uuid4(), query="Question", top_k=1)

    prompt = generator.calls[0]["user_prompt"]
    assert result.abstained is False
    assert str(match.chunk_id) in prompt
    assert full_text not in prompt


@pytest.mark.asyncio
async def test_rag_propagates_provider_unavailability():
    with pytest.raises(GenerationProviderUnavailable):
        await RagService(
            None,
            retrieval_service=FakeRetrievalService([_match()]),
            generation_provider=FakeGenerationProvider(
                error=GenerationProviderUnavailable("missing model")
            ),
        ).answer(owner_id=uuid4(), query="Question", top_k=1)
