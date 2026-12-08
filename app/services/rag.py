"""Conversational retrieval-augmented generation pipeline.

The pipeline is implemented manually (no ``RetrievalQAChain``):

    1. load conversation history from Redis;
    2. embed the user question;
    3. similarity-search Qdrant for the most relevant chunks;
    4. build a grounded prompt from the retrieved context + history;
    5. call the LLM;
    6. persist the turn back to Redis and return the answer with sources.

The system prompt instructs the model to rely on the retrieved context and to
say that it does not know when the answer is not present, so it does not invent
information.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.core.config import Settings
from app.services.embedding import BaseEmbedder
from app.services.llm import BaseLLM
from app.services.memory import ConversationMemory
from app.services.vector_store import SearchResult, VectorStore

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions strictly using the "
    "provided document context.\n"
    "Rules:\n"
    "1. Use ONLY the information found in the CONTEXT section.\n"
    "2. If the answer is not contained in the context, reply that you could not "
    "find that information in the available documents. Do NOT invent or guess.\n"
    "3. Be concise and answer in the same language as the user's question.\n"
    "4. Do not mention the words 'context' or 'chunks'; cite the source file "
    "names when helpful."
)

NO_CONTEXT_SYSTEM_PROMPT = (
    "You are a helpful assistant. No relevant documents were found for the "
    "user's question. Politely explain that you could not find the information "
    "in the available documents and suggest uploading a relevant document. "
    "Do NOT invent an answer."
)

_SNIPPET_LENGTH = 240


@dataclass(slots=True)
class RAGAnswer:
    """The result of a RAG turn."""

    answer: str
    used_context: bool
    sources: list[SearchResult] = field(default_factory=list)


class RAGService:
    """Manual RAG pipeline with Redis-backed multi-turn memory."""

    def __init__(
        self,
        *,
        embedder: BaseEmbedder,
        vector_store: VectorStore,
        memory: ConversationMemory,
        llm: BaseLLM,
        settings: Settings,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._memory = memory
        self._llm = llm
        self._settings = settings

    # -------------------------------------------------------------- Retrieval
    def retrieve(
        self, question: str, *, top_k: int | None = None
    ) -> list[SearchResult]:
        """Embed ``question`` and return the most relevant chunks."""
        limit = top_k or self._settings.top_k
        query_vector = self._embedder.embed_query(question)
        results = self._vector_store.search(
            query_vector,
            top_k=limit,
            score_threshold=self._settings.score_threshold,
        )
        logger.debug("Retrieved %d chunks for query.", len(results))
        return results

    # ------------------------------------------------------------------ Prompt
    @staticmethod
    def _format_context(results: list[SearchResult]) -> str:
        """Render retrieved chunks into a single context block."""
        blocks: list[str] = []
        for index, result in enumerate(results, start=1):
            source = result.filename or result.document_id
            blocks.append(
                f"[{index}] (source: {source}, chunk {result.chunk_index}, "
                f"score: {result.score:.3f})\n{result.text}"
            )
        return "\n\n".join(blocks)

    def _build_messages(
        self,
        question: str,
        results: list[SearchResult],
        history: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """Assemble the chat messages sent to the LLM."""
        if results:
            system = SYSTEM_PROMPT
            context = self._format_context(results)
            user_content = (
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION: {question}\n\n"
                "Answer the question using only the context above."
            )
        else:
            system = NO_CONTEXT_SYSTEM_PROMPT
            user_content = (
                f"QUESTION: {question}\n\n"
                "No relevant documents were retrieved. Tell the user you could "
                "not find the answer in the available documents."
            )

        # History is included so follow-up questions keep their context.
        return [{"role": "system", "content": system}, *history,
                {"role": "user", "content": user_content}]

    # -------------------------------------------------------------------- Run
    def answer(
        self, session_id: str, question: str, *, top_k: int | None = None
    ) -> RAGAnswer:
        """Run a full RAG turn for ``question`` within ``session_id``."""
        history = self._memory.get_history(session_id)
        results = self.retrieve(question, top_k=top_k)

        messages = self._build_messages(question, results, history)
        answer_text = self._llm.generate(messages)

        self._memory.append_turn(session_id, question, answer_text)

        return RAGAnswer(
            answer=answer_text,
            used_context=bool(results),
            sources=results,
        )

    @staticmethod
    def snippet(text: str) -> str:
        """Return a short, single-line excerpt of ``text``."""
        collapsed = " ".join(text.split())
        if len(collapsed) <= _SNIPPET_LENGTH:
            return collapsed
        return collapsed[:_SNIPPET_LENGTH].rstrip() + "..."
