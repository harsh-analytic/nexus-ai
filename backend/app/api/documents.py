
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.dependencies import get_current_user
from backend.app.db.database import get_db
from backend.app.models.document import Document
from backend.app.models.user import User
from backend.app.services.document_service import extract_document_text
from sqlalchemy import select

from backend.app.schemas.document import DocumentResponse
from backend.app.models.document_chunk import DocumentChunk
from backend.app.services.chunking_service import chunk_text
from backend.app.services.embedding_service import EmbeddingService

router = APIRouter(prefix="/documents", tags=["Documents"])



@router.post("/", status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    filename, extracted_text = await extract_document_text(file)

    document = Document(
        filename=filename,
        content_type=file.content_type or "application/octet-stream",
        status="processing",
        extracted_text=extracted_text,
        owner_id=UUID(str(current_user.id)),
    )

    db.add(document)

    try:
        await db.flush()

        chunks = chunk_text(extracted_text)

        for index, content in enumerate(chunks):
            db.add(
                DocumentChunk(
                    document_id=document.id,
                    chunk_index=index,
                    content=content,
                )
            )

        document.status = "processed"

        await db.commit()
        await db.refresh(document)

    except Exception:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to save document",
        )

    try:
        await EmbeddingService(db).embed_document_chunks(document.id)
    except Exception:
        # Document and chunks are already committed. Backfill can safely retry.
        pass

    return {
        "id": str(document.id),
        "filename": document.filename,
        "status": document.status,
        "created_at": document.created_at,
    }


@router.get("/", response_model=list[DocumentResponse])
async def list_my_documents(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Document)
        .where(Document.owner_id == current_user.id)
        .order_by(Document.created_at.desc())
    )

    return result.scalars().all()



@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.owner_id == current_user.id,
        )
    )

    document = result.scalar_one_or_none()

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    return document
