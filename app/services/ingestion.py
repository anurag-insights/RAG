"""Document ingestion orchestration.

Ties together text extraction, chunking, embedding, vector indexing and
metadata persistence:

    bytes -> text -> chunks -> embeddings -> Qdrant (vectors) + SQLite (metadata)
"""

from __future__ import annotations

import logging
import uuid

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import NoExtractableTextError
from app.db.models import Chunk, Document
from app.services.chunking import chunk_text
from app.services.document_loader import extract_text
from app.services.embedding import BaseEmbedder
from app.services.vector_store import VectorRecord, VectorStore

logger = logging.getLogger(__name__)


class IngestionService:
    """Ingest uploaded documents into the vector store and metadata database."""

    def __init__(
        self,
        *,
        embedder: BaseEmbedder,
        vector_store: VectorStore,
        settings: Settings,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._settings = settings

    def ingest(
        self,
        db: Session,
        *,
        filename: str,
        data: bytes,
        content_type: str | None = None,
        strategy: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> Document:
        """Extract, chunk, embed and index an uploaded document.

        Args:
            db: Active database session.
            filename: Original file name.
            data: Raw file bytes.
            content_type: Optional MIME type.
            strategy: Chunking strategy (``fixed`` or ``recursive``).
            chunk_size: Optional chunk size override.
            chunk_overlap: Optional chunk overlap override.

        Returns:
            The persisted :class:`Document` with its chunks.

        Raises:
            UnsupportedFileTypeError: for unsupported uploads.
            DocumentProcessingError: when extraction/chunking fails.
            EmbeddingError / VectorStoreError: on downstream service failures.
        """
        resolved_strategy = (strategy or self._settings.default_chunk_strategy).lower()
        resolved_size = chunk_size or self._settings.chunk_size
        resolved_overlap = (
            self._settings.chunk_overlap if chunk_overlap is None else chunk_overlap
        )

        # Ensure the collection exists (idempotent, cheap after the first call).
        self._vector_store.ensure_collection()

        # 1. Extract text.
        text = extract_text(filename, data, content_type)

        # 2. Chunk text.
        chunks = chunk_text(text, resolved_strategy, resolved_size, resolved_overlap)
        if not chunks:
            raise NoExtractableTextError(
                f"No chunks produced from '{filename}'. The document may be too short."
            )

        document_id = str(uuid.uuid4())

        # 3. Embed all chunks in a single batched call.
        vectors = self._embedder.embed_documents(chunks)

        # 4. Index vectors in Qdrant.
        records = [
            VectorRecord(
                vector_id=str(uuid.uuid4()),
                vector=vector,
                document_id=document_id,
                chunk_index=index,
                text=chunk,
                filename=filename,
                chunk_strategy=resolved_strategy,
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors))
        ]
        self._vector_store.upsert(records)

        # 5. Persist metadata in SQLite. On failure, clean up the vectors so the
        #    store stays consistent with the metadata database.
        document = Document(
            id=document_id,
            filename=filename,
            content_type=content_type or "application/octet-stream",
            size_bytes=len(data),
            chunk_strategy=resolved_strategy,
            chunk_size=resolved_size,
            chunk_overlap=resolved_overlap,
            chunk_count=len(chunks),
            character_count=len(text),
            status="processed",
        )
        document.chunks = [
            Chunk(
                vector_id=record.vector_id,
                document_id=document_id,
                chunk_index=record.chunk_index,
                text=record.text,
                character_count=len(record.text),
            )
            for record in records
        ]

        try:
            db.add(document)
            db.commit()
            db.refresh(document)
        except Exception:
            db.rollback()
            logger.exception("Failed to persist document metadata; rolling back vectors.")
            try:
                self._vector_store.delete_document(document_id)
            except Exception:  # noqa: BLE001 - best effort cleanup
                logger.warning("Vector cleanup failed for %s", document_id)
            raise

        logger.info(
            "Ingested '%s' -> document_id=%s chunks=%d strategy=%s",
            filename,
            document_id,
            len(chunks),
            resolved_strategy,
        )
        return document
