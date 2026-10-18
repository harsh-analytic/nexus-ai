import sys

import pytest
from sqlalchemy.engine import URL

from backend.app.scripts import evaluate_rag as evaluate_rag_script
from backend.app.services.rag_evaluation import (
    EvaluationDataset,
    EvaluationPassage,
    EvaluationQuestion,
    _retrieval_comparison_report,
    evaluate_retrieval,
    evaluate_retrieval_comparison,
    load_evaluation_dataset,
    validate_postgres_evaluation_url,
)


class FakeRetriever:
    def __init__(self, rankings):
        self.rankings = rankings
        self.calls = []

    def retrieve(self, *, query, passages, top_k):
        _ = passages
        self.calls.append((query, top_k))
        return self.rankings[query][:top_k]


def _dataset():
    return EvaluationDataset(
        version="test-v1",
        passages=[
            EvaluationPassage("passage-a", "A"),
            EvaluationPassage("passage-b", "B"),
        ],
        questions=[
            EvaluationQuestion("answerable-hit", "hit", ["passage-a"], False),
            EvaluationQuestion("answerable-miss", "miss", ["passage-a"], False),
            EvaluationQuestion("insufficient", "unknown", [], True),
        ],
    )


def test_evaluation_report_has_deterministic_recall_and_safety_checks():
    report = evaluate_retrieval(
        _dataset(),
        top_k=1,
        retriever=FakeRetriever(
            {
                "hit": ["passage-a", "passage-b"],
                "miss": ["passage-b", "passage-a"],
                "unknown": ["passage-b", "passage-a"],
            }
        ),
    )

    assert report["evaluated_queries"] == 3
    assert report["retrieval"] == {
        "metric": "Recall@K",
        "definition": (
            "answerable queries with at least one expected relevant passage in "
            "the top K divided by all answerable evaluated queries"
        ),
        "hits": 1,
        "denominator_answerable_queries": 2,
        "recall_at_k": 0.5,
    }
    assert report["safety_checks"] == {
        "citation_integrity_passed": True,
        "fabricated_citations_rejected": True,
        "insufficient_evidence_abstentions": 1,
        "insufficient_evidence_queries": 1,
    }
    assert report["measures_generation_quality"] is False


def test_version_controlled_dataset_is_synthetic_and_has_expected_question_types():
    dataset = load_evaluation_dataset()

    assert dataset.version == "rag_eval_v1"
    assert len(dataset.passages) == 3
    assert any(question.insufficient_evidence for question in dataset.questions)
    assert any(not question.insufficient_evidence for question in dataset.questions)


def test_semantic_and_hybrid_recall_comparison_uses_same_dataset_and_top_k():
    dataset = _dataset()

    comparison = evaluate_retrieval_comparison(dataset, top_k=1)

    assert comparison["dataset_version"] == dataset.version
    assert comparison["top_k"] == 1
    assert comparison["answerable_queries"] == 2
    assert set(comparison["semantic_only"]) == {"hits", "recall_at_k"}
    assert set(comparison["hybrid"]) == {"hits", "recall_at_k"}
    assert comparison["hybrid_keyword_ranking"] == (
        "in-memory lexical token-overlap approximation"
    )
    assert comparison["backend"] == "in-memory evaluation approximation"


def test_postgres_evaluation_url_accepts_only_isolated_test_target():
    valid_url = URL.create(
        "postgresql+asyncpg",
        username="nexus_test",
        password="not-printed",
        host="127.0.0.1",
        port=5434,
        database="nexus_test",
    ).render_as_string(hide_password=False)

    parsed = validate_postgres_evaluation_url(valid_url)

    assert parsed.host == "127.0.0.1"
    assert parsed.port == 5434
    assert parsed.database == "nexus_test"


@pytest.mark.parametrize(
    "database_url",
    [
        "postgresql+asyncpg://user:secret@127.0.0.1:5433/nexus",
        "postgresql+asyncpg://user:secret@127.0.0.1:5434/nexus",
        "postgresql+asyncpg://user:secret@localhost:5434/nexus_test",
        "not-a-database-url",
    ],
)
def test_postgres_evaluation_url_rejects_any_non_test_target(database_url):
    with pytest.raises(ValueError, match="evaluation"):
        validate_postgres_evaluation_url(database_url)


def test_postgres_comparison_uses_shared_recall_definition_for_both_backends():
    dataset = _dataset()
    comparison = _retrieval_comparison_report(
        dataset,
        top_k=1,
        semantic_rankings={
            "answerable-hit": ["passage-a"],
            "answerable-miss": ["passage-b"],
            "insufficient": [],
        },
        hybrid_rankings={
            "answerable-hit": ["passage-b"],
            "answerable-miss": ["passage-a"],
            "insufficient": ["passage-b"],
        },
        backend="PostgreSQL production retrieval services",
        hybrid_keyword_ranking="PostgreSQL plainto_tsquery/ts_rank_cd",
    )

    assert comparison["semantic_only"] == {"hits": 1, "recall_at_k": 0.5}
    assert comparison["hybrid"] == {"hits": 1, "recall_at_k": 0.5}
    assert comparison["answerable_queries"] == 2
    assert comparison["hybrid_keyword_ranking"] == (
        "PostgreSQL plainto_tsquery/ts_rank_cd"
    )
    assert comparison["safety_checks"] == {
        "citation_integrity_passed": True,
        "fabricated_citations_rejected": True,
        "insufficient_evidence_abstentions": 1,
        "insufficient_evidence_queries": 1,
    }


def test_postgres_cli_mode_never_falls_back_to_in_memory(monkeypatch, capsys):
    dataset = _dataset()
    database_url = "postgresql+asyncpg://nexus_test:secret@127.0.0.1:5434/nexus_test"
    in_memory_calls = []

    def record_in_memory_call(*args, **kwargs):
        in_memory_calls.append((args, kwargs))

    monkeypatch.setattr(sys, "argv", ["evaluate_rag", "--postgres"])
    monkeypatch.setenv("POSTGRES_INTEGRATION_DATABASE_URL", database_url)
    monkeypatch.setattr(evaluate_rag_script, "load_evaluation_dataset", lambda _: dataset)
    monkeypatch.setattr(
        evaluate_rag_script,
        "evaluate_retrieval",
        record_in_memory_call,
    )
    monkeypatch.setattr(
        evaluate_rag_script,
        "evaluate_retrieval_comparison",
        record_in_memory_call,
    )

    async def fake_postgres_comparison(dataset, *, database_url, top_k):
        assert database_url.endswith("/nexus_test")
        return {
            "dataset_version": dataset.version,
            "top_k": top_k,
            "answerable_queries": 2,
            "backend": "PostgreSQL production retrieval services",
            "semantic_only": {"hits": 1, "recall_at_k": 0.5},
            "hybrid": {"hits": 2, "recall_at_k": 1.0},
        }

    monkeypatch.setattr(
        evaluate_rag_script,
        "evaluate_retrieval_comparison_postgres",
        fake_postgres_comparison,
    )

    evaluate_rag_script.main()

    output = capsys.readouterr().out
    assert "PostgreSQL production retrieval services" in output
    assert "semantic_only=1/2 (0.5)" in output
    assert "hybrid=2/2 (1.0)" in output
    assert "secret" not in output
    assert not in_memory_calls


def test_postgres_cli_mode_requires_integration_url_without_fallback(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate_rag", "--postgres"])
    monkeypatch.delenv("POSTGRES_INTEGRATION_DATABASE_URL", raising=False)

    with pytest.raises(SystemExit) as error:
        evaluate_rag_script.main()

    assert error.value.code == 2
