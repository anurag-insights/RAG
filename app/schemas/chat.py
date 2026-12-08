"""Schemas for the conversational RAG endpoint."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """A single user turn in a conversation."""

    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Conversation identifier used to keep chat memory.",
        examples=["session-123"],
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="The user's question.",
        examples=["What does the document say about onboarding?"],
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Override the number of retrieved chunks for this turn.",
    )


class SourceReference(BaseModel):
    """A retrieved chunk used to ground the answer."""

    document_id: str
    filename: str | None = None
    chunk_index: int
    score: float = Field(..., description="Similarity score (higher is better).")
    snippet: str = Field(..., description="Short excerpt of the chunk.")


class ChatResponse(BaseModel):
    """Answer generated from retrieved document context."""

    session_id: str
    answer: str
    used_context: bool = Field(
        ..., description="Whether any relevant context was retrieved."
    )
    sources: list[SourceReference] = Field(default_factory=list)


class RetrieveRequest(BaseModel):
    """Request for a retrieval-only lookup (no LLM call)."""

    message: str = Field(..., min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class RetrieveResponse(BaseModel):
    """The chunks retrieved for a query."""

    query: str
    sources: list[SourceReference] = Field(default_factory=list)
