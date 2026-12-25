from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status
from sqlalchemy import case, delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.dependencies import get_current_user
from backend.app.db.database import get_db
from backend.app.models.document import Document
from backend.app.models.document_chunk import DocumentChunk
from backend.app.models.user import User
from backend.app.schemas.document import DocumentResponse
from backend.app.services.chunking_service import chunk_text
from backend.app.services.document_service import extract_document_text
from backend.app.services.embedding_service import COMPLETED, EmbeddingService

router = APIRouter(prefix="/documents", tags=["Documents"])


async def _chunk_counts_for_document(
    db: AsyncSession,
    document_id: UUID,
) -> tuple[int, int]:
    row = (
        await db.execute(
            select(
                func.count(DocumentChunk.id),
                func.coalesce(
                    func.sum(
                        case(
                            (DocumentChunk.embedding_status == COMPLETED, 1),
                            else_=0,
                        )
                    ),
                    0,
                ),
            ).where(DocumentChunk.document_id == document_id)
        )
    ).one()
    return int(row[0] or 0), int(row[1] or 0)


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

    chunk_count, embedded_chunk_count = await _chunk_counts_for_document(db, document.id)

    return {
        "id": str(document.id),
        "filename": document.filename,
        "status": document.status,
        "created_at": document.created_at,
        "chunk_count": chunk_count,
        "embedded_chunk_count": embedded_chunk_count,
    }


@router.get("/", response_model=list[DocumentResponse])
async def list_my_documents(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    statement = (
        select(
            Document,
            func.count(DocumentChunk.id).label("chunk_count"),
            func.coalesce(
                func.sum(
                    case(
                        (DocumentChunk.embedding_status == COMPLETED, 1),
                        else_=0,
                    )
                ),
                0,
            ).label("embedded_chunk_count"),
        )
        .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
        .where(Document.owner_id == current_user.id)
        .group_by(Document.id)
        .order_by(Document.created_at.desc())
    )
    rows = (await db.execute(statement)).all()
    return [
        DocumentResponse(
            id=doc.id,
            filename=doc.filename,
            content_type=doc.content_type,
            status=doc.status,
            created_at=doc.created_at,
            chunk_count=int(chunk_count or 0),
            embedded_chunk_count=int(embedded_chunk_count or 0),
        )
        for doc, chunk_count, embedded_chunk_count in rows
    ]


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

    chunk_count, embedded_chunk_count = await _chunk_counts_for_document(db, document.id)
    return DocumentResponse(
        id=document.id,
        filename=document.filename,
        content_type=document.content_type,
        status=document.status,
        created_at=document.created_at,
        chunk_count=chunk_count,
        embedded_chunk_count=embedded_chunk_count,
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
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

    # Explicitly delete chunks so SQLite tests without FK cascade match PostgreSQL behavior.
    await db.execute(
        delete(DocumentChunk).where(DocumentChunk.document_id == document.id)
    )
    await db.delete(document)
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
