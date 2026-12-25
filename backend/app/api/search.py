from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.dependencies import get_current_user
from backend.app.db.database import get_db
from backend.app.models.user import User
from backend.app.schemas.search import (
    HybridSearchResponse,
    HybridSearchResult,
    SemanticSearchRequest,
    SemanticSearchResponse,
    SemanticSearchResult,
)
from backend.app.services.embedding_service import EmbeddingValidationError
from backend.app.services.semantic_search_service import SemanticSearchService


router = APIRouter(prefix="/search", tags=["Search"])


@router.post("/semantic", response_model=SemanticSearchResponse)
async def semantic_search(
    request: SemanticSearchRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        matches = await SemanticSearchService(db).search(
            owner_id=current_user.id,
            query=request.query,
            top_k=request.top_k,
        )
    except (EmbeddingValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Semantic search is temporarily unavailable",
        ) from exc

    return SemanticSearchResponse(
        results=[
            SemanticSearchResult(
                document_id=match.document_id,
                filename=match.filename,
                chunk_id=match.chunk_id,
                chunk_text=match.chunk_text,
                cosine_distance=match.cosine_distance,
            )
            for match in matches
        ]
    )


@router.post("/hybrid", response_model=HybridSearchResponse)
async def hybrid_search(
    request: SemanticSearchRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        matches = await SemanticSearchService(db).search_hybrid(
            owner_id=current_user.id,
            query=request.query,
            top_k=request.top_k,
        )
    except (EmbeddingValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Hybrid search is temporarily unavailable",
        ) from exc

    results: list[HybridSearchResult] = []
    for match in matches:
        matched_by: list[str] = []
        if match.semantic_distance is not None:
            matched_by.append("semantic")
        if match.keyword_rank is not None:
            matched_by.append("keyword")
        results.append(
            HybridSearchResult(
                document_id=match.document_id,
                filename=match.filename,
                chunk_id=match.chunk_id,
                chunk_text=match.chunk_text,
                rrf_score=match.rrf_score,
                semantic_distance=match.semantic_distance,
                keyword_rank=match.keyword_rank,
                matched_by=matched_by,
            )
        )

    return HybridSearchResponse(results=results)
