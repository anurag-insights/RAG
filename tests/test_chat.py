"""Tests for the conversational RAG API."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_retrieve_returns_relevant_chunks(client: TestClient, ingest_document) -> None:
    ingest_document()

    response = client.post(
        "/api/v1/chat/retrieve",
        json={"message": "How does Zephyr use quantum entanglement to synchronise clocks?"},
    )

    assert response.status_code == 200
    sources = response.json()["sources"]
    assert sources, "expected at least one relevant chunk"
    assert any("Zephyr" in source["snippet"] for source in sources)
    assert sources[0]["score"] > 0


def test_chat_answers_from_context(
    client: TestClient, ingest_document, fake_llm, fake_answer
) -> None:
    ingest_document()

    response = client.post(
        "/api/v1/chat",
        json={
            "session_id": "chat-1",
            "message": "How does Zephyr synchronise clocks?",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == fake_answer
    assert body["used_context"] is True
    assert body["sources"]

    # The retrieved context must be part of the prompt sent to the LLM.
    prompt = fake_llm.calls[-1][-1]["content"]
    assert "CONTEXT:" in prompt
    assert "Zephyr" in prompt


def test_chat_without_relevant_context(
    client: TestClient, ingest_document, settings, monkeypatch
) -> None:
    ingest_document()

    # Force the similarity threshold impossibly high so nothing is retrieved.
    monkeypatch.setattr(settings, "score_threshold", 1.0)

    response = client.post(
        "/api/v1/chat",
        json={"session_id": "chat-empty", "message": "Tell me about the weather"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["used_context"] is False
    assert body["sources"] == []


def test_multi_turn_conversation_uses_session_memory(
    client: TestClient, ingest_document
) -> None:
    ingest_document()

    client.post(
        "/api/v1/chat",
        json={"session_id": "mem-1", "message": "What is Zephyr?"},
    )
    client.post(
        "/api/v1/chat",
        json={"session_id": "mem-1", "message": "Who founded Acme Corp?"},
    )

    history = client.app.state.memory.get_history("mem-1")
    assert [message["role"] for message in history] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]

    # A different session must not see the first session's history.
    assert client.app.state.memory.get_history("mem-2") == []


def test_clear_session_removes_memory(client: TestClient) -> None:
    client.post(
        "/api/v1/chat",
        json={"session_id": "clr-1", "message": "Hello there"},
    )
    assert client.app.state.memory.get_history("clr-1")

    response = client.delete("/api/v1/chat/clr-1")
    assert response.status_code == 200
    assert client.app.state.memory.get_history("clr-1") == []


def test_chat_validates_payload(client: TestClient) -> None:
    response = client.post("/api/v1/chat", json={"session_id": "x", "message": ""})
    assert response.status_code == 422
