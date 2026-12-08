"""Redis-backed conversation memory.

Chat history is stored per ``session_id`` in a Redis list. Each turn is a JSON
encoded ``{"role": ..., "content": ...}`` object, which keeps the memory
backend compatible with the OpenAI chat message format used by the LLM client.
"""

from __future__ import annotations

import json
import logging

import redis

from app.core.config import Settings
from app.core.exceptions import MemoryStoreError

logger = logging.getLogger(__name__)

Message = dict[str, str]


class ConversationMemory:
    """Persist and retrieve multi-turn conversation history in Redis."""

    def __init__(
        self,
        client: "redis.Redis",
        *,
        prefix: str = "rag",
        ttl_seconds: int = 86400,
        max_messages: int = 20,
    ) -> None:
        self._client = client
        self._prefix = prefix
        self._ttl = ttl_seconds
        self._max_messages = max_messages

    def _key(self, session_id: str) -> str:
        return f"{self._prefix}:chat:{session_id}"

    def health(self) -> bool:
        """Return ``True`` when Redis is reachable."""
        try:
            return bool(self._client.ping())
        except Exception:  # noqa: BLE001
            return False

    def get_history(self, session_id: str) -> list[Message]:
        """Return the stored conversation history for ``session_id``.

        The returned list is ordered oldest-first and contains only
        ``role``/``content`` entries.
        """
        try:
            raw_items = self._client.lrange(self._key(session_id), 0, -1)
        except redis.RedisError as exc:
            raise MemoryStoreError(f"Failed to read conversation history: {exc}") from exc

        history: list[Message] = []
        for raw in raw_items:
            try:
                decoded = json.loads(raw)
            except (TypeError, ValueError):
                logger.warning("Skipping malformed history entry: %r", raw)
                continue
            if isinstance(decoded, dict) and "role" in decoded and "content" in decoded:
                history.append(
                    {"role": str(decoded["role"]), "content": str(decoded["content"])}
                )
        return history

    def append(self, session_id: str, role: str, content: str) -> None:
        """Append a single message and refresh the session TTL.

        The list is trimmed to ``max_messages`` so memory stays bounded.
        """
        key = self._key(session_id)
        payload = json.dumps({"role": role, "content": content}, ensure_ascii=False)
        try:
            pipe = self._client.pipeline()
            pipe.rpush(key, payload)
            pipe.ltrim(key, -self._max_messages, -1)
            pipe.expire(key, self._ttl)
            pipe.execute()
        except redis.RedisError as exc:
            raise MemoryStoreError(f"Failed to persist conversation turn: {exc}") from exc

    def append_turn(self, session_id: str, user_message: str, assistant_message: str) -> None:
        """Convenience helper to store a user + assistant pair."""
        self.append(session_id, "user", user_message)
        self.append(session_id, "assistant", assistant_message)

    def clear(self, session_id: str) -> None:
        """Delete all history for ``session_id``."""
        try:
            self._client.delete(self._key(session_id))
        except redis.RedisError as exc:
            raise MemoryStoreError(f"Failed to clear conversation: {exc}") from exc


def build_redis_client(settings: Settings) -> "redis.Redis":
    """Create a Redis client from the configured URL."""
    return redis.Redis.from_url(
        settings.redis_url,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
    )
