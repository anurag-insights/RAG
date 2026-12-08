"""Embedding generation.

The default implementation wraps a Sentence-Transformers model. The model is
loaded lazily (and cached) so that importing the application does not trigger a
multi-hundred-megabyte download; this also keeps unit tests fast, since they
inject a lightweight stand-in embedder.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from app.core.config import Settings
from app.core.exceptions import EmbeddingError

logger = logging.getLogger(__name__)


class BaseEmbedder(ABC):
    """Interface every embedder must implement."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of the produced vectors."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents/chunks."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string.

        The default implementation delegates to :meth:`embed_documents`.
        """
        return self.embed_documents([text])[0]


class SentenceTransformerEmbedder(BaseEmbedder):
    """Embedder backed by a Sentence-Transformers model."""

    def __init__(
        self,
        model_name: str,
        *,
        dimension: int | None = None,
        batch_size: int = 32,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self._dimension = dimension
        self._model = None

    def _load_model(self):  # type: ignore[no-untyped-def]
        """Load the underlying model on first use."""
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise EmbeddingError(
                "sentence-transformers is not installed. Install it with "
                "'pip install sentence-transformers' or configure a different "
                "embedder."
            ) from exc

        logger.info("Loading embedding model '%s' ...", self.model_name)
        try:
            self._model = SentenceTransformer(self.model_name)
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(
                f"Failed to load embedding model '{self.model_name}': {exc}"
            ) from exc
        self._dimension = self._model.get_sentence_embedding_dimension()
        logger.info(
            "Embedding model loaded (dimension=%s).", self._dimension
        )
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._load_model()
        assert self._dimension is not None  # for type checkers
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        try:
            vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc
        return [vector.tolist() for vector in vectors]


def build_embedder(settings: Settings) -> BaseEmbedder:
    """Factory returning the embedder configured in ``settings``."""
    return SentenceTransformerEmbedder(
        settings.embedding_model,
        dimension=settings.embedding_dim,
        batch_size=settings.embedding_batch_size,
        normalize=settings.normalize_embeddings,
    )
