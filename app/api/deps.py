"""FastAPI dependencies.

Service instances are created once during application startup and stored on
``app.state``. These dependency functions simply fetch them, which keeps request
handlers thin and makes the services easy to override in tests via
``app.dependency_overrides``.
"""

from __future__ import annotations

from fastapi import Request

from app.core.config import Settings, get_settings
from app.db.database import get_db
from app.services.booking import BookingService
from app.services.embedding import BaseEmbedder
from app.services.ingestion import IngestionService
from app.services.llm import BaseLLM
from app.services.memory import ConversationMemory
from app.services.rag import RAGService
from app.services.vector_store import VectorStore

__all__ = [
    "get_app_settings",
    "get_db",
    "get_embedder",
    "get_vector_store",
    "get_memory",
    "get_llm",
    "get_ingestion_service",
    "get_rag_service",
    "get_booking_service",
]


def get_app_settings() -> Settings:
    """Return the cached application settings."""
    return get_settings()


def get_embedder(request: Request) -> BaseEmbedder:
    """Return the shared embedding service."""
    return request.app.state.embedder


def get_vector_store(request: Request) -> VectorStore:
    """Return the shared vector store."""
    return request.app.state.vector_store


def get_memory(request: Request) -> ConversationMemory:
    """Return the shared conversation memory."""
    return request.app.state.memory


def get_llm(request: Request) -> BaseLLM:
    """Return the shared LLM client."""
    return request.app.state.llm


def get_ingestion_service(request: Request) -> IngestionService:
    """Return the shared ingestion service."""
    return request.app.state.ingestion_service


def get_rag_service(request: Request) -> RAGService:
    """Return the shared RAG service."""
    return request.app.state.rag_service


def get_booking_service(request: Request) -> BookingService:
    """Return the shared booking service."""
    return request.app.state.booking_service
