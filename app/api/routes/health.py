"""Health and readiness endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


@router.get("/", summary="Service root")
def root() -> dict[str, str]:
    """Basic service banner."""
    return {
        "service": "Document RAG + Interview Booking API",
        "docs": "/docs",
        "openapi": "/openapi.json",
    }


@router.get("/health", summary="Liveness and dependency status")
def health(request: Request) -> dict[str, object]:
    """Report the status of the external dependencies.

    This endpoint never raises: each dependency is probed independently so the
    caller can see exactly what is available.
    """
    state = request.app.state
    checks: dict[str, object] = {}
    overall = True

    # Vector database (Qdrant).
    try:
        vector_store = getattr(state, "vector_store", None)
        qdrant_ok = bool(vector_store and vector_store.health())
    except Exception:  # noqa: BLE001
        qdrant_ok = False
    checks["qdrant"] = qdrant_ok
    overall = overall and qdrant_ok

    # Conversation memory (Redis).
    try:
        memory = getattr(state, "memory", None)
        redis_ok = bool(memory and memory.health())
    except Exception:  # noqa: BLE001
        redis_ok = False
    checks["redis"] = redis_ok
    overall = overall and redis_ok

    # LLM configuration (key present).
    try:
        llm = getattr(state, "llm", None)
        llm_ok = bool(llm and llm.health())
    except Exception:  # noqa: BLE001
        llm_ok = False
    checks["llm"] = llm_ok

    # Embedding model (already constructed; lazy load means "available").
    checks["embeddings"] = getattr(state, "embedder", None) is not None

    return {"status": "ok" if overall else "degraded", "checks": checks}
