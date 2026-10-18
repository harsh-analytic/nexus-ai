from backend.app.services.rag_evaluation import (
    EvaluationDataset,
    EvaluationPassage,
    EvaluationQuestion,
    evaluate_retrieval,
    load_evaluation_dataset,
)


class FakeRetriever:
    def __init__(self, rankings):
        self.rankings = rankings
        self.calls = []

    def retrieve(self, *, query, passages, top_k):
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
