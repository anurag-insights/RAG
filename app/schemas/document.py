"""Schemas related to document ingestion."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class ChunkStrategy(str, Enum):
    """Available chunking strategies."""

    FIXED = "fixed"
    RECURSIVE = "recursive"


class DocumentUploadResponse(BaseModel):
    """Returned after a document has been ingested and indexed."""

    document_id: str = Field(..., description="Generated document identifier.")
    filename: str
    content_type: str
    size_bytes: int
    chunk_strategy: ChunkStrategy
    chunk_count: int
    character_count: int
    status: str = Field("processed", description="Ingestion status.")


class ChunkRead(BaseModel):
    """A single chunk belonging to a document."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    vector_id: str
    chunk_index: int
    text: str
    character_count: int


class DocumentRead(BaseModel):
    """Summary view of an ingested document."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    content_type: str
    size_bytes: int
    chunk_strategy: str
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    character_count: int
    status: str
    error_message: str | None = None
    created_at: datetime


class DocumentDetail(DocumentRead):
    """A document together with its chunks."""

    chunks: list[ChunkRead] = Field(default_factory=list)
