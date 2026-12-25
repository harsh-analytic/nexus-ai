from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class SemanticSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4_000)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        query = value.strip()
        if not query:
            raise ValueError("query must not be blank")
        return query


class SemanticSearchResult(BaseModel):
    document_id: UUID
    filename: str
    chunk_id: UUID
    chunk_text: str
    cosine_distance: float = Field(
        description="Cosine distance; lower values are more similar. This is not a probability.",
    )


class SemanticSearchResponse(BaseModel):
    results: list[SemanticSearchResult]


class HybridSearchResult(BaseModel):
    document_id: UUID
    filename: str
    chunk_id: UUID
    chunk_text: str
    rrf_score: float = Field(
        description="Reciprocal Rank Fusion score (k=60); higher values rank higher.",
    )
    semantic_distance: float | None = Field(
        default=None,
        description="Cosine distance from pgvector when matched semantically; lower is closer.",
    )
    keyword_rank: float | None = Field(
        default=None,
        description="PostgreSQL ts_rank_cd score when matched lexically; higher is stronger.",
    )
    matched_by: list[str] = Field(default_factory=list)


class HybridSearchResponse(BaseModel):
    results: list[HybridSearchResult]
