from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    id: UUID
    filename: str
    content_type: str
    status: str
    created_at: datetime
    chunk_count: int = 0
    embedded_chunk_count: int = 0

    model_config = ConfigDict(from_attributes=True)
