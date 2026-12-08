"""Application configuration.

All runtime configuration is sourced from environment variables (optionally
loaded from a local ``.env`` file). No secret is ever hard-coded; every
credential is read from the environment.

The :func:`get_settings` accessor is cached so the same ``Settings`` instance
is reused across the process.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------ App
    app_name: str = "Document RAG + Interview Booking API"
    environment: str = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])

    # ------------------------------------------------------------------ LLM
    # Any OpenAI-compatible chat completion endpoint works.
    openai_api_key: Optional[str] = None
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 800
    llm_timeout_seconds: float = 60.0

    # ------------------------------------------------------------ Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    embedding_batch_size: int = 32
    normalize_embeddings: bool = True

    # --------------------------------------------------------------- Qdrant
    # Resolution order for the Qdrant client:
    #   1. qdrant_url (remote/self-hosted server)
    #   2. qdrant_use_memory / qdrant_path (local, server-less mode)
    #   3. qdrant_host + qdrant_port (default local server)
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "documents"
    qdrant_use_memory: bool = False
    qdrant_path: Optional[str] = None

    # ---------------------------------------------------------------- Redis
    redis_url: str = "redis://localhost:6379/0"
    redis_key_prefix: str = "rag"
    conversation_ttl_seconds: int = 60 * 60 * 24  # 24 hours
    max_history_messages: int = 20

    # ------------------------------------------------------------------- DB
    database_url: str = "sqlite:///./data/app.db"

    # ------------------------------------------------------------ Retrieval
    top_k: int = 4
    # Minimum cosine similarity for a chunk to be considered relevant.
    score_threshold: float = 0.2

    # ------------------------------------------------------------ Ingestion
    default_chunk_strategy: str = "recursive"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    max_upload_size_mb: int = 20
    upload_dir: str = "./data/uploads"

    # -------------------------------------------------------------- Booking
    booking_open_hour: int = 9
    booking_close_hour: int = 18

    # ------------------------------------------------------------ Validators
    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        """Allow ``CORS_ORIGINS`` to be provided as a comma separated string."""
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("default_chunk_strategy")
    @classmethod
    def _validate_strategy(cls, value: str) -> str:
        allowed = {"fixed", "recursive"}
        normalized = value.strip().lower()
        if normalized not in allowed:
            raise ValueError(f"chunk strategy must be one of {sorted(allowed)}")
        return normalized

    # ------------------------------------------------------------ Properties
    @property
    def upload_path(self) -> Path:
        """Filesystem path where uploaded files are persisted."""
        return Path(self.upload_dir).expanduser().resolve()

    @property
    def upload_size_limit_bytes(self) -> int:
        """Maximum accepted upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings instance."""
    return Settings()
