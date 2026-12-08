"""Schemas for interview booking."""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class BookingCreate(BaseModel):
    """Structured booking request (non-conversational entry point)."""

    name: str = Field(..., min_length=1, max_length=256)
    email: EmailStr
    preferred_date: date = Field(..., description="Desired interview date (YYYY-MM-DD).")
    preferred_time: str = Field(
        ...,
        description="Desired start time in 24h 'HH:MM' format.",
        examples=["14:30"],
    )
    notes: str | None = Field(default=None, max_length=1000)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("name must not be empty")
        return stripped

    @field_validator("preferred_time")
    @classmethod
    def _validate_time(cls, value: str) -> str:
        """Normalise and validate the ``HH:MM`` time string."""
        from app.services.booking import normalize_time  # local import: avoid cycle

        normalized = normalize_time(value)
        if normalized is None:
            raise ValueError("preferred_time must be a valid time such as '09:30' or '2pm'")
        return normalized


class BookingRead(BaseModel):
    """A persisted booking."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    email: str
    preferred_date: date
    preferred_time: str
    status: str
    session_id: str | None = None
    notes: str | None = None
    created_at: datetime


class BookingChatRequest(BaseModel):
    """A user turn in the conversational booking flow."""

    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        examples=["I'd like to book an interview for next Monday at 2pm. I'm Jane."],
    )


class BookingChatResponse(BaseModel):
    """Response from the conversational booking flow."""

    session_id: str
    reply: str = Field(..., description="Assistant reply to show to the user.")
    status: str = Field(
        ...,
        description="One of 'in_progress', 'awaiting_info' or 'confirmed'.",
    )
    missing_fields: list[str] = Field(default_factory=list)
    booking: BookingRead | None = Field(
        default=None, description="Present once the booking is confirmed."
    )
