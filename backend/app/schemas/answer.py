from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from backend.app.core.config import settings


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4_000)
    top_k: int = Field(default=settings.rag_default_top_k, ge=1, le=settings.rag_max_top_k)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        query = value.strip()
        if not query:
            raise ValueError("query must not be blank")
        return query


class AnswerCitation(BaseModel):
    document_id: UUID
    filename: str
    chunk_id: UUID


class AnswerResponse(BaseModel):
    answer: str
    abstained: bool
    citations: list[AnswerCitation]
