"""Tests for the document ingestion API."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_ingest_txt_and_list(client: TestClient, ingest_document, sample_document) -> None:
    data = ingest_document("fixed")

    assert data["status"] == "processed"
    assert data["chunk_count"] >= 1
    assert data["character_count"] == len(sample_document)
    assert data["chunk_strategy"] == "fixed"

    listing = client.get("/api/v1/documents")
    assert listing.status_code == 200
    ids = [item["id"] for item in listing.json()]
    assert data["document_id"] in ids


def test_reingest_with_recursive_strategy(
    client: TestClient, ingest_document
) -> None:
    data = ingest_document("recursive")
    assert data["chunk_strategy"] == "recursive"
    assert data["chunk_count"] >= 1


def test_document_detail_returns_chunks(client: TestClient, ingest_document) -> None:
    data = ingest_document()
    response = client.get(f"/api/v1/documents/{data['document_id']}")

    assert response.status_code == 200
    body = response.json()
    assert len(body["chunks"]) == data["chunk_count"]
    assert all(chunk["text"] for chunk in body["chunks"])


def test_delete_document_removes_it(client: TestClient, ingest_document) -> None:
    data = ingest_document()

    deleted = client.delete(f"/api/v1/documents/{data['document_id']}")
    assert deleted.status_code == 204

    assert client.get(f"/api/v1/documents/{data['document_id']}").status_code == 404


def test_unsupported_file_type_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents",
        files={"file": ("data.csv", b"a,b\n1,2\n", "text/csv")},
    )
    assert response.status_code == 415


def test_empty_file_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert response.status_code == 400


def test_whitespace_only_file_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents",
        files={"file": ("blank.txt", b"   \n\t  ", "text/plain")},
    )
    assert response.status_code == 422


def test_chunk_overlap_validation(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents",
        files={"file": ("a.txt", b"hello world " * 30, "text/plain")},
        data={"chunk_size": 100, "chunk_overlap": 100},
    )
    assert response.status_code == 422


def test_missing_document_returns_404(client: TestClient) -> None:
    assert client.get("/api/v1/documents/does-not-exist").status_code == 404
