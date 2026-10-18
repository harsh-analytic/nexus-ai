"""Repeatable, database-free retrieval evaluation over synthetic passages."""

import json
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from backend.app.core.config import settings
from backend.app.services.embedding_service import EmbeddingService, FastEmbedProvider
from backend.app.services.rag_service import RagService
from backend.app.services.semantic_search_service import SemanticSearchMatch


DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[1] / "evaluation" / "data" / "rag_eval_v1.json"
)


@dataclass(frozen=True)
class EvaluationPassage:
    passage_id: str
    text: str


@dataclass(frozen=True)
class EvaluationQuestion:
    question_id: str
    query: str
    expected_relevant_passage_ids: list[str]
    insufficient_evidence: bool


@dataclass(frozen=True)
class EvaluationDataset:
    version: str
    passages: list[EvaluationPassage]
    questions: list[EvaluationQuestion]


def load_evaluation_dataset(path: Path = DEFAULT_DATASET_PATH) -> EvaluationDataset:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return EvaluationDataset(
        version=payload["dataset_version"],
        passages=[
            EvaluationPassage(passage_id=item["id"], text=item["text"])
            for item in payload["passages"]
        ],
        questions=[
            EvaluationQuestion(
                question_id=item["id"],
                query=item["query"],
                expected_relevant_passage_ids=item["expected_relevant_passage_ids"],
                insufficient_evidence=item["insufficient_evidence"],
            )
            for item in payload["questions"]
        ],
    )


class InMemorySemanticEvaluator:
    """Uses the configured embedding provider and cosine distance without database writes."""

    def __init__(self, provider: FastEmbedProvider | None = None) -> None:
        self.provider = provider or FastEmbedProvider()

    def retrieve(
        self,
        *,
        query: str,
        passages: list[EvaluationPassage],
        top_k: int,
    ) -> list[str]:
        vectors = self.provider.embed(
            [passage.text for passage in passages] + [query],
            settings.embedding_batch_size,
        )
        EmbeddingService._validate_vectors(vectors, len(passages) + 1)
        query_vector = vectors[-1]
        ranked = sorted(
            (
                (self._cosine_distance(query_vector, vector), passage.passage_id)
                for passage, vector in zip(passages, vectors[:-1], strict=True)
            ),
            key=lambda item: (item[0], item[1]),
        )
        return [passage_id for _, passage_id in ranked[:top_k]]

    @staticmethod
    def _cosine_distance(left: list[float], right: list[float]) -> float:
        numerator = sum(a * b for a, b in zip(left, right, strict=True))
        left_norm = sqrt(sum(value * value for value in left))
        right_norm = sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 1.0
        return 1.0 - (numerator / (left_norm * right_norm))


def evaluate_retrieval(
    dataset: EvaluationDataset,
    *,
    top_k: int,
    retriever: InMemorySemanticEvaluator | None = None,
) -> dict:
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    evaluator = retriever or InMemorySemanticEvaluator()
    answerable_queries = 0
    hits = 0
    insufficient_checks_passed = 0
    citation_checks_passed = True
    fabricated_citations_rejected = True
    query_results = []

    for question in dataset.questions:
        retrieved_ids = evaluator.retrieve(
            query=question.query,
            passages=dataset.passages,
            top_k=top_k,
        )
        if question.insufficient_evidence:
            insufficient_checks_passed += int(_insufficient_evidence_abstains(retrieved_ids))
            hit = None
        else:
            answerable_queries += 1
            hit = bool(set(retrieved_ids) & set(question.expected_relevant_passage_ids))
            hits += int(hit)
            valid, fabricated_rejected = _citation_checks(retrieved_ids)
            citation_checks_passed = citation_checks_passed and valid
            fabricated_citations_rejected = (
                fabricated_citations_rejected and fabricated_rejected
            )
        query_results.append(
            {
                "query_id": question.question_id,
                "insufficient_evidence": question.insufficient_evidence,
                "expected_relevant_passage_ids": question.expected_relevant_passage_ids,
                "retrieved_passage_ids": retrieved_ids,
                "hit": hit,
            }
        )

    return {
        "dataset_version": dataset.version,
        "embedding_model": settings.embedding_model,
        "embedding_revision": settings.embedding_model_revision,
        "top_k": top_k,
        "evaluated_queries": len(dataset.questions),
        "retrieval": {
            "metric": "Recall@K",
            "definition": (
                "answerable queries with at least one expected relevant passage in "
                "the top K divided by all answerable evaluated queries"
            ),
            "hits": hits,
            "denominator_answerable_queries": answerable_queries,
            "recall_at_k": hits / answerable_queries if answerable_queries else None,
        },
        "safety_checks": {
            "citation_integrity_passed": citation_checks_passed,
            "fabricated_citations_rejected": fabricated_citations_rejected,
            "insufficient_evidence_abstentions": insufficient_checks_passed,
            "insufficient_evidence_queries": sum(
                question.insufficient_evidence for question in dataset.questions
            ),
        },
        "query_results": query_results,
        "measures_generation_quality": False,
    }


def _matches_for_passage_ids(passage_ids: list[str]) -> list[SemanticSearchMatch]:
    return [
        SemanticSearchMatch(
            document_id=uuid5(NAMESPACE_URL, f"evaluation-document:{passage_id}"),
            filename="synthetic-evaluation.txt",
            chunk_id=uuid5(NAMESPACE_URL, f"evaluation-passage:{passage_id}"),
            chunk_text=passage_id,
            cosine_distance=0.0,
        )
        for passage_id in passage_ids
    ]


def _citation_checks(passage_ids: list[str]) -> tuple[bool, bool]:
    matches = _matches_for_passage_ids(passage_ids)
    if not matches:
        return False, False
    valid = RagService._validated_answer(
        json.dumps(
            {
                "status": "answered",
                "answer": "Synthetic grounded answer.",
                "citation_chunk_ids": [str(matches[0].chunk_id)],
            }
        ),
        matches,
    )
    fabricated = RagService._validated_answer(
        json.dumps(
            {
                "status": "answered",
                "answer": "Synthetic unsupported answer.",
                "citation_chunk_ids": [str(uuid4())],
            }
        ),
        matches,
    )
    return (not valid.abstained, fabricated.abstained and not fabricated.citations)


def _insufficient_evidence_abstains(passage_ids: list[str]) -> bool:
    answer = RagService._validated_answer(
        json.dumps(
            {
                "status": "insufficient",
                "answer": "",
                "citation_chunk_ids": [],
            }
        ),
        _matches_for_passage_ids(passage_ids),
    )
    return answer.abstained and not answer.citations
