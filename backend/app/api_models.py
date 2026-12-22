"""Public API request and response schemas."""

from pydantic import BaseModel, Field


class DocumentResponse(BaseModel):
    id: str
    filename: str
    created_at: str
    chunk_count: int


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=10)


class CitationResponse(BaseModel):
    id: str
    document_id: str
    filename: str
    page_number: int
    page_type: str
    excerpt: str


class HealthResponse(BaseModel):
    status: str


class SessionResponse(BaseModel):
    token: str
