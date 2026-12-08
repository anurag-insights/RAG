"""Qdrant vector store wrapper.

Responsibilities:
* create the collection with the correct vector configuration;
* upsert chunk vectors together with their payload metadata;
* run similarity search and translate the results into plain dataclasses;
* delete all points belonging to a document.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.core.config import Settings
from app.core.exceptions import VectorStoreError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class VectorRecord:
    """A single chunk to be stored in the vector database."""

    vector_id: str
    vector: list[float]
    document_id: str
    chunk_index: int
    text: str
    filename: str = ""
    chunk_strategy: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SearchResult:
    """A similarity-search hit."""

    vector_id: str
    score: float
    document_id: str
    chunk_index: int
    text: str
    filename: str = ""


class VectorStore:
    """Thin, testable wrapper around a :class:`qdrant_client.QdrantClient`."""

    def __init__(self, client: QdrantClient, collection_name: str, dimension: int) -> None:
        self._client = client
        self.collection_name = collection_name
        self.dimension = dimension

    # ------------------------------------------------------------- Lifecycle
    def ensure_collection(self, *, recreate: bool = False) -> None:
        """Create the collection if it does not exist yet.

        Args:
            recreate: When ``True`` any existing collection is dropped first.
        """
        try:
            exists = self._client.collection_exists(self.collection_name)
            if exists and recreate:
                logger.warning("Recreating collection '%s'.", self.collection_name)
                self._client.delete_collection(self.collection_name)
                exists = False

            if not exists:
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=qmodels.VectorParams(
                        size=self.dimension,
                        distance=qmodels.Distance.COSINE,
                    ),
                )
                logger.info(
                    "Created Qdrant collection '%s' (dim=%d).",
                    self.collection_name,
                    self.dimension,
                )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Failed to prepare Qdrant collection: {exc}"
            ) from exc

    def health(self) -> bool:
        """Return ``True`` when the vector store is reachable."""
        try:
            self._client.get_collection(self.collection_name)
            return True
        except Exception:  # noqa: BLE001
            return False

    def count(self) -> int:
        """Number of points currently stored."""
        try:
            return int(self._client.count(self.collection_name).count)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Failed to count points: {exc}") from exc

    # --------------------------------------------------------------- Writes
    def upsert(self, records: list[VectorRecord]) -> int:
        """Insert or update the given records. Returns the number upserted."""
        if not records:
            return 0
        for record in records:
            if len(record.vector) != self.dimension:
                raise VectorStoreError(
                    f"Embedding dimension mismatch: got {len(record.vector)} but the "
                    f"collection expects {self.dimension}. Check that EMBEDDING_DIM "
                    f"matches the configured embedding model."
                )
        points = [
            qmodels.PointStruct(
                id=record.vector_id,
                vector=record.vector,
                payload={
                    "document_id": record.document_id,
                    "chunk_index": record.chunk_index,
                    "text": record.text,
                    "filename": record.filename,
                    "chunk_strategy": record.chunk_strategy,
                    **record.metadata,
                },
            )
            for record in records
        ]
        try:
            self._client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Failed to upsert vectors: {exc}") from exc
        return len(points)

    def delete_document(self, document_id: str) -> None:
        """Remove every point that belongs to ``document_id``."""
        try:
            self._client.delete(
                collection_name=self.collection_name,
                points_selector=qmodels.FilterSelector(
                    filter=qmodels.Filter(
                        must=[
                            qmodels.FieldCondition(
                                key="document_id",
                                match=qmodels.MatchValue(value=document_id),
                            )
                        ]
                    )
                ),
                wait=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Failed to delete vectors for document {document_id}: {exc}"
            ) from exc

    # --------------------------------------------------------------- Reads
    def search(
        self,
        query_vector: list[float],
        *,
        top_k: int,
        score_threshold: float | None = None,
        document_id: str | None = None,
    ) -> list[SearchResult]:
        """Run a cosine similarity search.

        Args:
            query_vector: The embedded query.
            top_k: Maximum number of results to return.
            score_threshold: Optional minimum similarity score.
            document_id: Optional restriction to a single document.
        """
        query_filter = None
        if document_id is not None:
            query_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="document_id",
                        match=qmodels.MatchValue(value=document_id),
                    )
                ]
            )

        try:
            if hasattr(self._client, "query_points"):
                # qdrant-client >= 1.10
                response = self._client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    limit=top_k,
                    score_threshold=score_threshold,
                    query_filter=query_filter,
                    with_payload=True,
                )
                hits = list(response.points)
            else:  # pragma: no cover - older qdrant-client
                hits = self._client.search(
                    collection_name=self.collection_name,
                    query_vector=query_vector,
                    limit=top_k,
                    score_threshold=score_threshold,
                    query_filter=query_filter,
                    with_payload=True,
                )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Vector search failed: {exc}") from exc

        results: list[SearchResult] = []
        for hit in hits:
            payload = hit.payload or {}
            results.append(
                SearchResult(
                    vector_id=str(hit.id),
                    score=float(hit.score),
                    document_id=str(payload.get("document_id", "")),
                    chunk_index=int(payload.get("chunk_index", -1)),
                    text=str(payload.get("text", "")),
                    filename=str(payload.get("filename", "")),
                )
            )
        return results


def build_qdrant_client(settings: Settings) -> QdrantClient:
    """Create a configured :class:`QdrantClient` from the settings.

    Resolution order: explicit URL, then local in-memory / on-disk mode, then
    host + port for a running Qdrant server.
    """
    try:
        if settings.qdrant_url:
            logger.info("Connecting to Qdrant at %s", settings.qdrant_url)
            return QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
            )
        if settings.qdrant_use_memory:
            logger.info("Using in-memory Qdrant instance.")
            return QdrantClient(location=":memory:")
        if settings.qdrant_path:
            logger.info("Using on-disk Qdrant at %s", settings.qdrant_path)
            return QdrantClient(path=settings.qdrant_path)
        logger.info(
            "Connecting to Qdrant at %s:%s", settings.qdrant_host, settings.qdrant_port
        )
        return QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            api_key=settings.qdrant_api_key,
        )
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError(f"Failed to create Qdrant client: {exc}") from exc


def build_vector_store(settings: Settings) -> VectorStore:
    """Factory building a :class:`VectorStore` from the settings."""
    client = build_qdrant_client(settings)
    return VectorStore(client, settings.qdrant_collection, settings.embedding_dim)
