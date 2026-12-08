"""Interview booking endpoints (structured and conversational)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.orm import Session

from app.api.deps import get_booking_service, get_db
from app.db.models import Booking
from app.schemas.booking import (
    BookingChatRequest,
    BookingChatResponse,
    BookingCreate,
    BookingRead,
)
from app.services.booking import BookingService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/bookings", tags=["bookings"])


@router.post(
    "",
    response_model=BookingRead,
    summary="Book an interview from structured data",
)
def create_booking(
    payload: BookingCreate,
    response: Response,
    db: Session = Depends(get_db),
    service: BookingService = Depends(get_booking_service),
) -> Booking:
    """Create a booking.

    If an identical booking (same email, date and time) already exists the
    existing one is returned and the response status is ``200`` instead of
    ``201`` (idempotent behaviour, no duplicates are created).
    """
    booking, created = service.create_booking(db, payload)
    response.status_code = (
        status.HTTP_201_CREATED if created else status.HTTP_200_OK
    )
    if not created:
        response.headers["X-Booking-Existing"] = "true"
    return booking


@router.post(
    "/chat",
    response_model=BookingChatResponse,
    summary="Book an interview through natural conversation",
)
def booking_chat(
    payload: BookingChatRequest,
    db: Session = Depends(get_db),
    service: BookingService = Depends(get_booking_service),
) -> BookingChatResponse:
    """Advance the conversational booking flow by one user turn.

    The assistant collects the name, email, preferred date and time, asking
    follow-up questions until every field is present and valid. The booking is
    only saved once complete.
    """
    outcome = service.handle_message(
        db, session_id=payload.session_id, message=payload.message
    )
    return BookingChatResponse(
        session_id=payload.session_id,
        reply=outcome.reply,
        status=outcome.status,
        missing_fields=outcome.missing_fields,
        booking=BookingRead.model_validate(outcome.booking) if outcome.booking else None,
    )


@router.get("", response_model=list[BookingRead], summary="List bookings")
def list_bookings(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    service: BookingService = Depends(get_booking_service),
) -> list[Booking]:
    """Return all bookings, newest first."""
    return service.list_bookings(db, skip=max(skip, 0), limit=min(max(limit, 1), 500))


@router.get(
    "/{booking_id}",
    response_model=BookingRead,
    summary="Get a single booking",
)
def get_booking(
    booking_id: str,
    db: Session = Depends(get_db),
    service: BookingService = Depends(get_booking_service),
) -> Booking:
    """Return a booking by id."""
    return service.get_booking(db, booking_id)


@router.delete(
    "/{booking_id}",
    response_model=BookingRead,
    summary="Cancel a booking",
)
def cancel_booking(
    booking_id: str,
    db: Session = Depends(get_db),
    service: BookingService = Depends(get_booking_service),
) -> Booking:
    """Mark a booking as cancelled (soft delete)."""
    booking = service.get_booking(db, booking_id)
    booking.status = "cancelled"
    db.commit()
    db.refresh(booking)
    return booking
