"""FastAPI application factory and entry point.

Run locally with::

    uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.routes import booking, chat, health, ingestion
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.db.database import init_db
from app.services.booking import BookingService
from app.services.embedding import build_embedder
from app.services.ingestion import IngestionService
from app.services.llm import build_llm
from app.services.memory import ConversationMemory, build_redis_client
from app.services.rag import RAGService
from app.services.vector_store import build_vector_store

logger = logging.getLogger(__name__)

DESCRIPTION = """
A document-based conversational RAG service with interview booking.

* **Documents**: upload PDF/TXT files which are chunked, embedded and stored in
  Qdrant (metadata in SQLite).
* **Chat**: ask questions grounded in the ingested documents, with Redis-backed
  multi-turn memory.
* **Bookings**: book an interview either from structured data or through a
  natural conversation with the LLM.
"""


def _initialise_services(app: FastAPI, settings: Settings) -> None:
    """Build the service singletons and attach them to ``app.state``."""
    embedder = build_embedder(settings)
    vector_store = build_vector_store(settings)

    # Best-effort collection creation. If Qdrant is unavailable at startup the
    # app still boots; ingestion will surface a clear error (and retry the
    # collection creation) on first use.
    try:
        vector_store.ensure_collection()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not prepare the Qdrant collection at startup: %s", exc)

    redis_client = build_redis_client(settings)
    memory = ConversationMemory(
        redis_client,
        prefix=settings.redis_key_prefix,
        ttl_seconds=settings.conversation_ttl_seconds,
        max_messages=settings.max_history_messages,
    )
    llm = build_llm(settings)

    app.state.settings = settings
    app.state.embedder = embedder
    app.state.vector_store = vector_store
    app.state.redis = redis_client
    app.state.memory = memory
    app.state.llm = llm
    app.state.ingestion_service = IngestionService(
        embedder=embedder, vector_store=vector_store, settings=settings
    )
    app.state.rag_service = RAGService(
        embedder=embedder,
        vector_store=vector_store,
        memory=memory,
        llm=llm,
        settings=settings,
    )
    app.state.booking_service = BookingService(
        llm=llm, redis_client=redis_client, settings=settings
    )


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    configure_logging(settings.debug)

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # noqa: ANN202
        logger.info("Starting '%s' (%s).", settings.app_name, settings.environment)
        init_db()
        _initialise_services(app, settings)
        logger.info("Startup complete.")
        try:
            yield
        finally:
            redis_client = getattr(app.state, "redis", None)
            if redis_client is not None:
                try:
                    redis_client.close()
                except Exception:  # noqa: BLE001
                    logger.debug("Error while closing the Redis client.", exc_info=True)

    app = FastAPI(
        title=settings.app_name,
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(health.router)

    api_prefix = settings.api_v1_prefix
    app.include_router(ingestion.router, prefix=api_prefix)
    app.include_router(chat.router, prefix=api_prefix)
    app.include_router(booking.router, prefix=api_prefix)

    return app


app = create_app()
