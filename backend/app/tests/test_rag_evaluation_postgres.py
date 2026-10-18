"""Production retrieval evaluation against the isolated synthetic test database."""

import os

import pytest

from backend.app.services.rag_evaluation import (
    evaluate_retrieval_comparison_postgres,
    load_evaluation_dataset,
)


POSTGRES_INTEGRATION_DATABASE_URL = os.getenv("POSTGRES_INTEGRATION_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not POSTGRES_INTEGRATION_DATABASE_URL,
    reason=(
        "set POSTGRES_INTEGRATION_DATABASE_URL to the isolated "
        "127.0.0.1:5434/nexus_test database"
    ),
)


@pytest.mark.asyncio
async def test_postgres_evaluation_compares_production_retrieval_and_cleans_synthetic_rows():
    dataset = load_evaluation_dataset()
    comparison = await evaluate_retrieval_comparison_postgres(
        dataset,
        database_url=POSTGRES_INTEGRATION_DATABASE_URL,
        top_k=3,
    )

    assert comparison["dataset_version"] == dataset.version
    assert comparison["top_k"] == 3
    assert comparison["answerable_queries"] == sum(
        not question.insufficient_evidence for question in dataset.questions
    )
    assert comparison["backend"] == "PostgreSQL production retrieval services"
    assert comparison["hybrid_keyword_ranking"] == (
        "PostgreSQL plainto_tsquery/ts_rank_cd"
    )
    assert 0 <= comparison["semantic_only"]["recall_at_k"] <= 1
    assert 0 <= comparison["hybrid"]["recall_at_k"] <= 1
    assert comparison["synthetic_data_cleanup"] == {
        "chunks": len(dataset.passages),
        "documents": len(dataset.passages),
        "users": 1,
    }
