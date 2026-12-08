"""Conversational RAG endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, status

from app.api.deps import get_memory, get_rag_service
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    RetrieveRequest,
    RetrieveResponse,
    SourceReference,
)
from app.schemas.common import MessageResponse
from app.services.memory import ConversationMemory
from app.services.rag import RAGService
from app.services.vector_store import SearchResult

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


def _to_sources(results: list[SearchResult]) -> list[SourceReference]:
    """Map vector-store hits into API source references."""
    return [
        SourceReference(
            document_id=result.document_id,
            filename=result.filename or None,
            chunk_index=result.chunk_index,
            score=round(result.score, 4),
            snippet=RAGService.snippet(result.text),
        )
        for result in results
    ]


@router.post(
    "",
    response_model=ChatResponse,
    summary="Ask a question grounded in the ingested documents",
)
def chat(
    payload: ChatRequest,
    rag: RAGService = Depends(get_rag_service),
) -> ChatResponse:
    """Run one RAG turn using the conversation identified by ``session_id``.

    The answer is generated from the retrieved document context only; if no
    relevant context is found the model is instructed to say so rather than
    inventing an answer.
    """
    result = rag.answer(payload.session_id, payload.message, top_k=payload.top_k)
    return ChatResponse(
        session_id=payload.session_id,
        answer=result.answer,
        used_context=result.used_context,
        sources=_to_sources(result.sources),
    )


@router.post(
    "/retrieve",
    response_model=RetrieveResponse,
    summary="Retrieve relevant chunks without calling the LLM",
)
def retrieve(
    payload: RetrieveRequest,
    rag: RAGService = Depends(get_rag_service),
) -> RetrieveResponse:
    """Return the chunks most similar to the query (useful for debugging)."""
    results = rag.retrieve(payload.message, top_k=payload.top_k)
    return RetrieveResponse(query=payload.message, sources=_to_sources(results))


@router.delete(
    "/{session_id}",
    response_model=MessageResponse,
    status_code=status.HTTP_200_OK,
    summary="Clear the conversation history for a session",
)
def clear_session(
    session_id: str,
    memory: ConversationMemory = Depends(get_memory),
) -> MessageResponse:
    """Delete the stored chat memory for ``session_id``."""
    memory.clear(session_id)
    return MessageResponse(message=f"Conversation '{session_id}' cleared.")
