from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.dependencies import get_current_user
from backend.app.db.database import get_db
from backend.app.models.user import User
from backend.app.schemas.answer import AnswerCitation, AnswerRequest, AnswerResponse
from backend.app.services.generation_provider import GenerationProviderUnavailable
from backend.app.services.rag_service import RagService


router = APIRouter(prefix="/answers", tags=["Grounded answers"])


@router.post("", response_model=AnswerResponse)
async def answer_question(
    request: AnswerRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        result = await RagService(db).answer(
            owner_id=current_user.id,
            query=request.query,
            top_k=request.top_k,
        )
    except GenerationProviderUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Answer generation is temporarily unavailable",
        ) from exc

    return AnswerResponse(
        answer=result.answer,
        abstained=result.abstained,
        citations=[
            AnswerCitation(
                document_id=citation.document_id,
                filename=citation.filename,
                chunk_id=citation.chunk_id,
            )
            for citation in result.citations
        ],
    )
