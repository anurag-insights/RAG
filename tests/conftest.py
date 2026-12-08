"""Shared pytest fixtures.

The tests run fully offline:

* embeddings use a lightweight deterministic bag-of-words embedder;
* Qdrant runs in its in-memory server-less mode;
* Redis is replaced with ``fakeredis``;
* the LLM is replaced with a deterministic fake.

Environment variables are set *before* the application modules are imported so
that the SQLAlchemy engine and settings pick up the test configuration.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
from pathlib import Path

# --- Test environment (must run before importing app modules) ---------------
_TMP_DIR = Path(tempfile.mkdtemp(prefix="rag-tests-"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP_DIR / 'test.db').as_posix()}"
os.environ["QDRANT_USE_MEMORY"] = "true"
os.environ["QDRANT_COLLECTION"] = "test_documents"
os.environ["EMBEDDING_MODEL"] = "fake-embedder"
os.environ["EMBEDDING_DIM"] = "64"
os.environ["SCORE_THRESHOLD"] = "0.05"
os.environ["OPENAI_API_KEY"] = ""

# --- Imports (after the environment is configured) --------------------------
import fakeredis  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.db.database import Base, engine  # noqa: E402
from app.main import create_app  # noqa: E402
from app.services.booking import BookingService  # noqa: E402
from app.services.embedding import BaseEmbedder  # noqa: E402
from app.services.ingestion import IngestionService  # noqa: E402
from app.services.llm import BaseLLM  # noqa: E402
from app.services.memory import ConversationMemory  # noqa: E402
from app.services.rag import RAGService  # noqa: E402

_TOKEN_RE = re.compile(r"[a-z0-9]+")

FAKE_ANSWER = "Zephyr is the flagship product of Acme Corp."


class FakeEmbedder(BaseEmbedder):
    """Deterministic bag-of-words embedder (no model download required)."""

    def __init__(self, dimension: int = 64) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        tokens = _TOKEN_RE.findall(text.lower()) or ["<empty>"]
        for token in tokens:
            digest = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vector[digest % self._dimension] += 1.0
        # Tiny bias so the vector is never all-zero (cosine needs a direction).
        vector[0] += 1e-9
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]


class FakeLLM(BaseLLM):
    """Deterministic LLM stand-in that records the prompts it receives."""

    def __init__(self, answer: str = FAKE_ANSWER) -> None:
        self.answer = answer
        self.calls: list[list[dict[str, str]]] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append(messages)
        return self.answer

    def health(self) -> bool:
        return True


@pytest.fixture(scope="session")
def settings():
    """Cached application settings for the test session."""
    return get_settings()


@pytest.fixture()
def fake_embedder(settings) -> FakeEmbedder:
    return FakeEmbedder(dimension=settings.embedding_dim)


@pytest.fixture()
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture()
def fake_redis():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture()
def app(settings, fake_embedder, fake_llm, fake_redis):
    """A FastAPI app wired to the offline test doubles."""
    # Fresh schema for every test.
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    application = create_app()

    with TestClient(application) as client:
        # The lifespan built real services; swap the external ones for fakes and
        # rebuild the services that hold references to them.
        state = client.app.state
        state.embedder = fake_embedder
        state.llm = fake_llm
        state.redis = fake_redis
        state.memory = ConversationMemory(
            fake_redis,
            prefix=settings.redis_key_prefix,
            ttl_seconds=settings.conversation_ttl_seconds,
            max_messages=settings.max_history_messages,
        )
        state.ingestion_service = IngestionService(
            embedder=fake_embedder,
            vector_store=state.vector_store,
            settings=settings,
        )
        state.rag_service = RAGService(
            embedder=fake_embedder,
            vector_store=state.vector_store,
            memory=state.memory,
            llm=fake_llm,
            settings=settings,
        )
        state.booking_service = BookingService(
            llm=fake_llm,
            redis_client=fake_redis,
            settings=settings,
        )

        # Keep dependency overrides consistent with app.state.
        from app.api import deps

        application.dependency_overrides[deps.get_embedder] = lambda: fake_embedder
        application.dependency_overrides[deps.get_memory] = lambda: state.memory
        application.dependency_overrides[deps.get_llm] = lambda: fake_llm
        application.dependency_overrides[deps.get_ingestion_service] = (
            lambda: state.ingestion_service
        )
        application.dependency_overrides[deps.get_rag_service] = (
            lambda: state.rag_service
        )
        application.dependency_overrides[deps.get_booking_service] = (
            lambda: state.booking_service
        )

        yield client

    application.dependency_overrides.clear()


@pytest.fixture()
def client(app) -> TestClient:
    return app


SAMPLE_DOCUMENT = (
    "Acme Corp was founded in 2019 by two engineers.\n\n"
    "Our flagship product, Zephyr, uses quantum entanglement to synchronise "
    "clocks across data centres.\n\n"
    "The onboarding process consists of three steps: laptop setup, security "
    "training and team introductions."
)


def ingest_sample(client: TestClient, strategy: str = "recursive") -> dict:
    """Helper: ingest the sample document and return the JSON response."""
    response = client.post(
        "/api/v1/documents",
        files={"file": ("sample.txt", SAMPLE_DOCUMENT.encode("utf-8"), "text/plain")},
        data={"strategy": strategy},
    )
    assert response.status_code == 201, response.text
    return response.json()


@pytest.fixture()
def sample_document() -> str:
    """The sample document text used across the tests."""
    return SAMPLE_DOCUMENT


@pytest.fixture()
def ingest_document(client):
    """Factory fixture that ingests the sample document via the API."""

    def _ingest(strategy: str = "recursive") -> dict:
        return ingest_sample(client, strategy)

    return _ingest


@pytest.fixture()
def fake_answer() -> str:
    """The deterministic answer returned by :class:`FakeLLM`."""
    return FAKE_ANSWER

