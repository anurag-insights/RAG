"""Document ingestion endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_ingestion_service, get_vector_store
from app.core.config import Settings, get_settings
from app.db.models import Document
from app.schemas.document import (
    ChunkStrategy,
    DocumentDetail,
    DocumentRead,
    DocumentUploadResponse,
)
from app.services.ingestion import IngestionService
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload, chunk and index a document",
)
async def upload_document(
    file: UploadFile = File(..., description="A PDF (.pdf) or text (.txt/.md) file."),
    strategy: ChunkStrategy | None = Form(
        default=None,
        description="Chunking strategy. Defaults to the configured strategy.",
    ),
    chunk_size: int | None = Form(
        default=None, ge=50, le=8000, description="Characters per chunk."
    ),
    chunk_overlap: int | None = Form(
        default=None, ge=0, le=4000, description="Overlap between chunks."
    ),
    db: Session = Depends(get_db),
    service: IngestionService = Depends(get_ingestion_service),
    settings: Settings = Depends(get_settings),
) -> DocumentUploadResponse:
    """Ingest an uploaded document.

    The file is validated, its text extracted, split into chunks with the chosen
    strategy, embedded, and stored in Qdrant; the metadata is persisted in
    SQLite.
    """
    contents = await file.read()
    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(contents) > settings.upload_size_limit_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"File exceeds the maximum allowed size of "
                f"{settings.max_upload_size_mb} MB."
            ),
        )
    if chunk_size is not None and chunk_overlap is not None and chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="chunk_overlap must be smaller than chunk_size.",
        )

    document = service.ingest(
        db,
        filename=file.filename or "upload",
        data=contents,
        content_type=file.content_type,
        strategy=strategy.value if strategy else None,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return DocumentUploadResponse(
        document_id=document.id,
        filename=document.filename,
        content_type=document.content_type,
        size_bytes=document.size_bytes,
        chunk_strategy=ChunkStrategy(document.chunk_strategy),
        chunk_count=document.chunk_count,
        character_count=document.character_count,
        status=document.status,
    )


@router.get("", response_model=list[DocumentRead], summary="List ingested documents")
def list_documents(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
) -> list[Document]:
    """Return ingested documents, newest first."""
    stmt = (
        select(Document)
        .order_by(Document.created_at.desc())
        .offset(max(skip, 0))
        .limit(min(max(limit, 1), 500))
    )
    return list(db.execute(stmt).scalars().all())


@router.get(
    "/{document_id}",
    response_model=DocumentDetail,
    summary="Get a document and its chunks",
)
def get_document(document_id: str, db: Session = Depends(get_db)) -> Document:
    """Return a single document together with its stored chunks."""
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return document


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document and its vectors",
)
def delete_document(
    document_id: str,
    db: Session = Depends(get_db),
    vector_store: VectorStore = Depends(get_vector_store),
) -> None:
    """Delete a document's metadata and all of its vectors."""
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )

    # Remove vectors first; if this fails we keep the metadata so the operation
    # can be retried safely.
    vector_store.delete_document(document_id)
    db.delete(document)
    db.commit()
