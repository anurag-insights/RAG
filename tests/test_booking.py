"""Tests for interview booking (structured and conversational)."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from app.services.booking import normalize_time, parse_date


# --------------------------------------------------------------------- Helpers
def _future_date(days: int = 3) -> str:
    return (date.today() + timedelta(days=days)).isoformat()


def _book_via_chat(
    client: TestClient, session_id: str, name: str, email: str, when: str
) -> dict:
    """Drive the conversational booking flow to completion."""
    client.post(
        "/api/v1/bookings/chat",
        json={"session_id": session_id, "message": "I would like to book an interview"},
    )
    client.post(
        "/api/v1/bookings/chat",
        json={"session_id": session_id, "message": f"My name is {name}"},
    )
    client.post(
        "/api/v1/bookings/chat",
        json={"session_id": session_id, "message": email},
    )
    response = client.post(
        "/api/v1/bookings/chat",
        json={"session_id": session_id, "message": when},
    )
    return response.json()


# ----------------------------------------------------------------- Unit tests
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("14:30", "14:30"),
        ("2:30 pm", "14:30"),
        ("2pm", "14:00"),
        ("9 am", "09:00"),
        ("12:00 am", "00:00"),
        ("not a time", None),
    ],
)
def test_normalize_time(raw: str, expected: str | None) -> None:
    assert normalize_time(raw) == expected


def test_parse_date_keywords() -> None:
    assert parse_date("tomorrow") == date.today() + timedelta(days=1)
    assert parse_date("today") == date.today()
    assert parse_date(_future_date(10)) == date.today() + timedelta(days=10)


# ------------------------------------------------------- Structured API tests
def test_create_booking(client: TestClient) -> None:
    payload = {
        "name": "Jane Doe",
        "email": "jane@example.com",
        "preferred_date": _future_date(),
        "preferred_time": "14:30",
    }
    response = client.post("/api/v1/bookings", json=payload)

    assert response.status_code == 201
    body = response.json()
    assert body["id"]
    assert body["status"] == "confirmed"
    assert body["preferred_time"] == "14:30"


def test_duplicate_booking_is_idempotent(client: TestClient) -> None:
    payload = {
        "name": "Jane Doe",
        "email": "jane@example.com",
        "preferred_date": _future_date(),
        "preferred_time": "14:30",
    }
    first = client.post("/api/v1/bookings", json=payload)
    second = client.post("/api/v1/bookings", json=payload)

    assert first.status_code == 201
    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]
    assert len(client.get("/api/v1/bookings").json()) == 1


def test_invalid_email_is_rejected(client: TestClient) -> None:
    payload = {
        "name": "Jane",
        "email": "not-an-email",
        "preferred_date": _future_date(),
        "preferred_time": "14:30",
    }
    assert client.post("/api/v1/bookings", json=payload).status_code == 422


def test_past_date_is_rejected(client: TestClient) -> None:
    payload = {
        "name": "Jane",
        "email": "jane@example.com",
        "preferred_date": (date.today() - timedelta(days=1)).isoformat(),
        "preferred_time": "14:30",
    }
    assert client.post("/api/v1/bookings", json=payload).status_code == 422


def test_out_of_hours_time_is_rejected(client: TestClient) -> None:
    payload = {
        "name": "Jane",
        "email": "jane@example.com",
        "preferred_date": _future_date(),
        "preferred_time": "20:00",
    }
    assert client.post("/api/v1/bookings", json=payload).status_code == 422


def test_cancel_booking(client: TestClient) -> None:
    payload = {
        "name": "Jane",
        "email": "jane@example.com",
        "preferred_date": _future_date(),
        "preferred_time": "14:30",
    }
    booking = client.post("/api/v1/bookings", json=payload).json()

    response = client.delete(f"/api/v1/bookings/{booking['id']}")
    assert response.status_code == 200
    assert response.json()["status"] == "cancelled"


def test_get_unknown_booking_returns_404(client: TestClient) -> None:
    assert client.get("/api/v1/bookings/unknown").status_code == 404


# -------------------------------------------------- Conversational API tests
def test_conversational_flow_collects_missing_fields(client: TestClient) -> None:
    session_id = "book-conv-1"

    first = client.post(
        "/api/v1/bookings/chat",
        json={"session_id": session_id, "message": "Hi, I'd like to book an interview"},
    ).json()

    assert first["status"] == "awaiting_info"
    assert "name" in first["missing_fields"]
    # Nothing is persisted while the booking is incomplete.
    assert client.get("/api/v1/bookings").json() == []

    result = _book_via_chat(
        client, session_id, "Jane Doe", "jane@example.com", f"{_future_date(4)} at 2pm"
    )

    assert result["status"] == "confirmed"
    assert result["booking"]["name"] == "Jane Doe"
    assert result["booking"]["email"] == "jane@example.com"
    assert result["booking"]["preferred_time"] == "14:00"
    assert len(client.get("/api/v1/bookings").json()) == 1


def test_conversational_booking_is_deduplicated(client: TestClient) -> None:
    when = f"{_future_date(6)} at 10:00"

    first = _book_via_chat(client, "dup-a", "John Smith", "john@example.com", when)
    second = _book_via_chat(client, "dup-b", "John Smith", "john@example.com", when)

    assert first["status"] == "confirmed"
    assert second["status"] == "confirmed"
    assert second["booking"]["id"] == first["booking"]["id"]
    assert len(client.get("/api/v1/bookings").json()) == 1


def test_invalid_field_is_re_requested(client: TestClient) -> None:
    session_id = "book-invalid"

    client.post(
        "/api/v1/bookings/chat",
        json={"session_id": session_id, "message": "book an interview"},
    )
    client.post(
        "/api/v1/bookings/chat",
        json={"session_id": session_id, "message": "My name is Jane"},
    )

    # An invalid (past) date should be rejected and re-requested.
    response = client.post(
        "/api/v1/bookings/chat",
        json={"session_id": session_id, "message": "jane@example.com"},
    ).json()
    assert response["status"] == "awaiting_info"

    past = (date.today() - timedelta(days=2)).isoformat()
    follow_up = client.post(
        "/api/v1/bookings/chat",
        json={"session_id": session_id, "message": f"{past} at 3pm"},
    ).json()

    assert follow_up["status"] == "awaiting_info"
    assert "preferred_date" in follow_up["missing_fields"]
    assert client.get("/api/v1/bookings").json() == []
