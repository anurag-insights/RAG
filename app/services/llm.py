"""LLM client.

The default implementation talks to any OpenAI-compatible ``/chat/completions``
endpoint over HTTP. The API key, base URL and model are read from environment
variables; nothing is hard-coded.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import httpx

from app.core.config import Settings
from app.core.exceptions import LLMError

logger = logging.getLogger(__name__)


class BaseLLM(ABC):
    """Interface for chat-completion capable language models."""

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Return the assistant reply for the given chat ``messages``."""

    def health(self) -> bool:
        """Best-effort readiness check; concrete clients may override."""
        return True


class OpenAICompatibleLLM(BaseLLM):
    """Chat client for OpenAI-compatible APIs (OpenAI, Azure-compat, vLLM...)."""

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 800,
        timeout: float = 60.0,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._default_temperature = temperature
        self._default_max_tokens = max_tokens
        self._timeout = timeout

    def health(self) -> bool:
        """The LLM is considered usable only when an API key is configured."""
        return bool(self._api_key)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        if not self._api_key:
            raise LLMError(
                "OPENAI_API_KEY is not configured. Set it in your environment or "
                ".env file to enable LLM answers."
            )

        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": (
                self._default_temperature if temperature is None else temperature
            ),
            "max_tokens": (
                self._default_max_tokens if max_tokens is None else max_tokens
            ),
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self._base_url}/chat/completions"

        try:
            response = httpx.post(
                url, json=payload, headers=headers, timeout=self._timeout
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

        if response.status_code >= 400:
            # Never echo the request (it contains the authorization header).
            raise LLMError(
                f"LLM provider returned HTTP {response.status_code}: "
                f"{response.text[:500]}"
            )

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected LLM response format: {exc}") from exc

        if content is None:
            raise LLMError("LLM returned an empty response.")

        return str(content).strip()


def build_llm(settings: Settings) -> BaseLLM:
    """Factory building the configured LLM client."""
    return OpenAICompatibleLLM(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_seconds,
    )
