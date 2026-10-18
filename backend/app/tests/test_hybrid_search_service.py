from uuid import UUID, uuid4

import pytest

from backend.app.services.semantic_search_service import (
    HybridSearchMatch,
    KeywordSearchMatch,
    SemanticSearchMatch,
    SemanticSearchService,
)


class FakeHybridService(SemanticSearchService):
    def __init__(self, semantic_matches, keyword_matches):
        self.semantic_matches = semantic_matches
        self.keyword_matches = keyword_matches
        self.calls = []

    async def search(self, **kwargs):
        self.calls.append(("semantic", kwargs))
        return self.semantic_matches

    async def search_keyword(self, **kwargs):
        self.calls.append(("keyword", kwargs))
        return self.keyword_matches


def _semantic_match(chunk_id: UUID) -> SemanticSearchMatch:
    return SemanticSearchMatch(
        document_id=uuid4(),
        filename="source.txt",
        chunk_id=chunk_id,
        chunk_text=str(chunk_id),
        cosine_distance=0.1,
    )


def _keyword_match(chunk_id: UUID) -> KeywordSearchMatch:
    return KeywordSearchMatch(
        document_id=uuid4(),
        filename="source.txt",
        chunk_id=chunk_id,
        chunk_text=str(chunk_id),
        rank=1.0,
    )


@pytest.mark.asyncio
async def test_hybrid_search_uses_rrf_scores_and_deduplicates_chunks():
    shared_id = UUID(int=10)
    semantic_only_id = UUID(int=20)
    keyword_only_id = UUID(int=30)
    service = FakeHybridService(
        [
            _semantic_match(shared_id),
            _semantic_match(semantic_only_id),
        ],
        [
            _keyword_match(shared_id),
            _keyword_match(keyword_only_id),
        ],
    )

    matches = await service.search_hybrid(owner_id=uuid4(), query="question")

    assert [match.chunk_id for match in matches] == [
        shared_id,
        semantic_only_id,
        keyword_only_id,
    ]
    assert [match.rrf_score for match in matches] == pytest.approx(
        [
            1 / 61 + 1 / 61,
            1 / 62,
            1 / 62,
        ]
    )
    assert len({match.chunk_id for match in matches}) == len(matches)
    assert service.calls[0][1]["top_k"] == 20
    assert service.calls[1][1] == {
        "owner_id": service.calls[0][1]["owner_id"],
        "query": "question",
    }


@pytest.mark.asyncio
async def test_hybrid_search_breaks_equal_rrf_scores_by_chunk_uuid():
    lower_id = UUID(int=1)
    higher_id = UUID(int=2)
    service = FakeHybridService(
        [_semantic_match(higher_id)],
        [_keyword_match(lower_id)],
    )

    matches = await service.search_hybrid(owner_id=uuid4(), query="question")

    assert [match.chunk_id for match in matches] == [lower_id, higher_id]
    assert matches[0].rrf_score == matches[1].rrf_score


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("semantic_matches", "keyword_matches", "expected_ids"),
    [
        ([], [_keyword_match(UUID(int=3))], [UUID(int=3)]),
        ([_semantic_match(UUID(int=4))], [], [UUID(int=4)]),
        ([], [], []),
    ],
)
async def test_hybrid_search_returns_results_when_either_path_is_empty(
    semantic_matches,
    keyword_matches,
    expected_ids,
):
    service = FakeHybridService(semantic_matches, keyword_matches)

    matches = await service.search_hybrid(owner_id=uuid4(), query="question")

    assert [match.chunk_id for match in matches] == expected_ids


@pytest.mark.asyncio
async def test_hybrid_search_applies_final_result_limit():
    semantic_matches = [_semantic_match(UUID(int=index)) for index in range(1, 9)]
    service = FakeHybridService(semantic_matches, [])

    matches = await service.search_hybrid(
        owner_id=uuid4(),
        query="question",
        top_k=3,
    )

    assert len(matches) == 3
