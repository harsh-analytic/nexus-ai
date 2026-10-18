"""Repeatable retrieval evaluation over synthetic passages."""

import json
import re
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from sqlalchemy import delete, select, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from backend.app.core.config import settings
from backend.app.models.document import Document
from backend.app.models.document_chunk import DocumentChunk
from backend.app.models.user import User
from backend.app.services.embedding_service import (
    COMPLETED,
    EmbeddingService,
    FastEmbedProvider,
)
from backend.app.services.rag_service import RagService
from backend.app.services.semantic_search_service import (
    SemanticSearchMatch,
    SemanticSearchService,
)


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


class InMemoryHybridEvaluator:
    """Combines semantic retrieval with a deterministic lexical approximation."""

    def __init__(
        self,
        semantic_retriever: InMemorySemanticEvaluator | None = None,
    ) -> None:
        self.semantic_retriever = semantic_retriever or InMemorySemanticEvaluator()

    def retrieve(
        self,
        *,
        query: str,
        passages: list[EvaluationPassage],
        top_k: int,
    ) -> list[str]:
        semantic_ids = self.semantic_retriever.retrieve(
            query=query,
            passages=passages,
            top_k=20,
        )
        query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        keyword_ranked = sorted(
            (
                (
                    len(query_terms & set(re.findall(r"[a-z0-9]+", passage.text.lower()))),
                    passage.passage_id,
                )
                for passage in passages
            ),
            key=lambda item: (-item[0], item[1]),
        )
        keyword_ids = [
            passage_id
            for overlap, passage_id in keyword_ranked
            if overlap > 0
        ][:20]

        scores: dict[str, float] = {}
        for ranked_ids in (semantic_ids, keyword_ids):
            for rank, passage_id in enumerate(ranked_ids, start=1):
                scores[passage_id] = scores.get(passage_id, 0.0) + 1 / (60 + rank)
        return sorted(scores, key=lambda passage_id: (-scores[passage_id], passage_id))[
            :top_k
        ]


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


def evaluate_retrieval_comparison(
    dataset: EvaluationDataset,
    *,
    top_k: int,
) -> dict:
    semantic_report = evaluate_retrieval(dataset, top_k=top_k)
    hybrid_report = evaluate_retrieval(
        dataset,
        top_k=top_k,
        retriever=InMemoryHybridEvaluator(),
    )
    return {
        "dataset_version": dataset.version,
        "top_k": top_k,
        "answerable_queries": semantic_report["retrieval"][
            "denominator_answerable_queries"
        ],
        "backend": "in-memory evaluation approximation",
        "semantic_only": {
            "hits": semantic_report["retrieval"]["hits"],
            "recall_at_k": semantic_report["retrieval"]["recall_at_k"],
        },
        "hybrid": {
            "hits": hybrid_report["retrieval"]["hits"],
            "recall_at_k": hybrid_report["retrieval"]["recall_at_k"],
        },
        "hybrid_keyword_ranking": "in-memory lexical token-overlap approximation",
    }


def validate_postgres_evaluation_url(database_url: str) -> URL:
    """Restrict database-backed evaluation to the dedicated local test database."""
    try:
        url = make_url(database_url)
    except (ArgumentError, TypeError, ValueError) as exc:
        raise ValueError("Invalid PostgreSQL evaluation URL.") from exc

    if (
        url.drivername != "postgresql+asyncpg"
        or url.host != "127.0.0.1"
        or url.port != 5434
        or url.database != "nexus_test"
        or not url.username
        or not url.password
    ):
        raise ValueError(
            "PostgreSQL evaluation is restricted to "
            "127.0.0.1:5434/nexus_test with asyncpg."
        )
    return url


async def evaluate_retrieval_comparison_postgres(
    dataset: EvaluationDataset,
    *,
    database_url: str,
    top_k: int,
    provider: FastEmbedProvider | None = None,
) -> dict:
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    url = validate_postgres_evaluation_url(database_url)
    engine = create_async_engine(url)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    owner_id = uuid4()
    embedding_provider = provider or FastEmbedProvider()
    schema_validated = False
    comparison_report: dict | None = None
    cleanup_counts: dict[str, int] | None = None
    try:
        async with engine.connect() as connection:
            schema_state = (
                await connection.execute(
                    text(
                        """
                        SELECT
                          (SELECT version_num FROM alembic_version) AS revision,
                          EXISTS (
                            SELECT 1 FROM information_schema.columns
                            WHERE table_schema = 'public'
                              AND table_name = 'document_chunks'
                              AND column_name = 'content_tsv'
                              AND udt_name = 'tsvector'
                              AND is_generated = 'ALWAYS'
                              AND generation_expression
                                  ILIKE '%to_tsvector%english%'
                          ) AS has_generated_vector,
                          EXISTS (
                            SELECT 1 FROM pg_indexes
                            WHERE schemaname = 'public'
                              AND tablename = 'document_chunks'
                              AND indexname = 'ix_document_chunks_content_tsv'
                              AND indexdef ILIKE '%USING gin%'
                          ) AS has_gin_index
                        """
                    )
                )
            ).one()
        if (
            schema_state.revision != "8f3c2a1b9d40"
            or not schema_state.has_generated_vector
            or not schema_state.has_gin_index
        ):
            raise RuntimeError(
                "The isolated evaluation database must be at migration "
                "8f3c2a1b9d40 with the generated full-text column and GIN index."
            )
        schema_validated = True

        passage_vectors = embedding_provider.embed(
            [passage.text for passage in dataset.passages],
            settings.embedding_batch_size,
        )
        EmbeddingService._validate_vectors(
            passage_vectors,
            expected_count=len(dataset.passages),
        )

        async with session_factory() as session:
            chunk_to_passage = await _seed_evaluation_corpus(
                session,
                dataset=dataset,
                owner_id=owner_id,
                passage_vectors=passage_vectors,
            )
            await session.commit()

            retrieval_service = SemanticSearchService(
                session,
                provider=embedding_provider,
            )
            semantic_rankings: dict[str, list[str]] = {}
            hybrid_rankings: dict[str, list[str]] = {}

            for question in dataset.questions:
                semantic_matches = await retrieval_service.search(
                    owner_id=owner_id,
                    query=question.query,
                    top_k=top_k,
                )
                hybrid_matches = await retrieval_service.search_hybrid(
                    owner_id=owner_id,
                    query=question.query,
                    top_k=top_k,
                )
                semantic_rankings[question.question_id] = [
                    chunk_to_passage[match.chunk_id]
                    for match in semantic_matches
                ]
                hybrid_rankings[question.question_id] = [
                    chunk_to_passage[match.chunk_id]
                    for match in hybrid_matches
                ]

        comparison_report = _retrieval_comparison_report(
            dataset,
            top_k=top_k,
            semantic_rankings=semantic_rankings,
            hybrid_rankings=hybrid_rankings,
            backend="PostgreSQL production retrieval services",
            hybrid_keyword_ranking="PostgreSQL plainto_tsquery/ts_rank_cd",
        )
    finally:
        try:
            if schema_validated:
                cleanup_counts = await _cleanup_evaluation_owner(
                    session_factory,
                    owner_id,
                    expected_passages=len(dataset.passages),
                )
        finally:
            await engine.dispose()
    if comparison_report is None or cleanup_counts is None:
        raise RuntimeError("PostgreSQL evaluation did not complete its cleanup.")
    comparison_report["synthetic_data_cleanup"] = cleanup_counts
    return comparison_report


async def _seed_evaluation_corpus(
    session: AsyncSession,
    *,
    dataset: EvaluationDataset,
    owner_id: UUID,
    passage_vectors: list[list[float]],
) -> dict[UUID, str]:
    owner = User(
        id=owner_id,
        email=f"rag-eval-{owner_id}@example.invalid",
        password_hash="synthetic-evaluation-only",
    )
    session.add(owner)
    await session.flush()
    chunk_to_passage: dict[UUID, str] = {}
    for index, (passage, vector) in enumerate(
        zip(dataset.passages, passage_vectors, strict=True)
    ):
        document = Document(
            filename=f"synthetic-{index}.txt",
            content_type="text/plain",
            status="processed",
            extracted_text=passage.text,
            owner_id=owner_id,
        )
        session.add(document)
        await session.flush()
        chunk_id = uuid4()
        chunk_to_passage[chunk_id] = passage.passage_id
        session.add(
            DocumentChunk(
                id=chunk_id,
                document_id=document.id,
                chunk_index=0,
                content=passage.text,
                embedding=vector,
                embedding_model=settings.embedding_model,
                embedding_revision=settings.embedding_model_revision,
                embedding_status=COMPLETED,
            )
        )
    await session.flush()
    return chunk_to_passage


async def _cleanup_evaluation_owner(
    session_factory: async_sessionmaker[AsyncSession],
    owner_id: UUID,
    *,
    expected_passages: int,
) -> dict[str, int]:
    async with session_factory() as session:
        document_ids = select(Document.id).where(Document.owner_id == owner_id)
        chunks = await session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id.in_(document_ids))
        )
        documents = await session.execute(delete(Document).where(Document.owner_id == owner_id))
        users = await session.execute(delete(User).where(User.id == owner_id))
        await session.commit()
    counts = {
        "chunks": chunks.rowcount,
        "documents": documents.rowcount,
        "users": users.rowcount,
    }
    expected = {"chunks": expected_passages, "documents": expected_passages, "users": 1}
    if all(count == 0 for count in counts.values()):
        return counts
    if counts != expected:
        raise RuntimeError("PostgreSQL evaluation did not remove all synthetic records.")
    return counts


def _retrieval_comparison_report(
    dataset: EvaluationDataset,
    *,
    top_k: int,
    semantic_rankings: dict[str, list[str]],
    hybrid_rankings: dict[str, list[str]],
    backend: str,
    hybrid_keyword_ranking: str,
) -> dict:
    answerable = [
        question for question in dataset.questions
        if not question.insufficient_evidence
    ]

    def measure(rankings: dict[str, list[str]]) -> dict:
        hits = sum(
            bool(set(rankings[question.question_id][:top_k])
                 & set(question.expected_relevant_passage_ids))
            for question in answerable
        )
        return {
            "hits": hits,
            "recall_at_k": hits / len(answerable) if answerable else None,
        }

    citation_integrity_passed = True
    fabricated_citations_rejected = True
    insufficient_abstentions = 0
    for question in dataset.questions:
        retrieved_ids = hybrid_rankings[question.question_id][:top_k]
        if question.insufficient_evidence:
            insufficient_abstentions += int(
                _insufficient_evidence_abstains(retrieved_ids)
            )
        else:
            citation_valid, fabricated_rejected = _citation_checks(retrieved_ids)
            citation_integrity_passed = citation_integrity_passed and citation_valid
            fabricated_citations_rejected = (
                fabricated_citations_rejected and fabricated_rejected
            )

    return {
        "dataset_version": dataset.version,
        "top_k": top_k,
        "answerable_queries": len(answerable),
        "recall_at_k_definition": (
            "answerable queries with at least one expected relevant passage in "
            "the top K divided by all answerable evaluated queries"
        ),
        "backend": backend,
        "semantic_only": measure(semantic_rankings),
        "hybrid": measure(hybrid_rankings),
        "safety_checks": {
            "citation_integrity_passed": citation_integrity_passed,
            "fabricated_citations_rejected": fabricated_citations_rejected,
            "insufficient_evidence_abstentions": insufficient_abstentions,
            "insufficient_evidence_queries": sum(
                question.insufficient_evidence for question in dataset.questions
            ),
        },
        "hybrid_keyword_ranking": hybrid_keyword_ranking,
        "query_results": {
            question.question_id: {
                "expected_relevant_passage_ids": question.expected_relevant_passage_ids,
                "semantic_only": semantic_rankings[question.question_id][:top_k],
                "hybrid": hybrid_rankings[question.question_id][:top_k],
            }
            for question in dataset.questions
        },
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
