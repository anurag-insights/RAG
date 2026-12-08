"""Conversational interview booking.

The flow is driven by a small deterministic state machine for *understanding*
the user's message (extracting and validating fields) and uses the LLM only for
*phrasing* the assistant's reply. This separation keeps bookings reliable even
when the LLM is unavailable, while still providing a natural conversation.

Guarantees:
* partial bookings that are in progress are kept in Redis and never persisted;
* a booking is written to SQLite only once every required field is valid;
* repeated requests for the same slot (same email/date/time) return the
  existing booking instead of creating a duplicate.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import date, timedelta

from dateutil import parser as date_parser
import redis
from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import BookingValidationError, NotFoundError
from app.db.models import Booking
from app.schemas.booking import BookingCreate
from app.services.llm import BaseLLM

logger = logging.getLogger(__name__)

# Order matters: the assistant asks for these fields in this order.
REQUIRED_FIELDS: tuple[str, ...] = ("name", "email", "preferred_date", "preferred_time")

_FIELD_PROMPTS: dict[str, str] = {
    "name": "What's your name?",
    "email": "What's your email address?",
    "preferred_date": "Which date would you prefer for the interview? (e.g. 2026-03-12)",
    "preferred_time": "What time works best for you? (e.g. 14:30)",
}

_EMAIL_ADAPTER: TypeAdapter[EmailStr] = TypeAdapter(EmailStr)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

_NAME_PATTERNS = [
    re.compile(
        r"(?:my name is|i am|i'm|this is|name is|call me)\s+"
        r"([A-Za-z][A-Za-z'\-]*(?:\s+[A-Za-z][A-Za-z'\-]*){0,2})",
        re.IGNORECASE,
    )
]

_WEEKDAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)

_DATE_PATTERNS = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+"
        r"\d{1,2}(?:st|nd|rd|th)?(?:,?\s*\d{4})?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?"
        r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*(?:,?\s*\d{4})?\b",
        re.IGNORECASE,
    ),
]

_TIME_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.IGNORECASE)
_CLOCK_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_BARE_HOUR_RE = re.compile(r"\b(\d{1,2})\b")

# Words that may be captured by the name regex but are not part of a name.
_NAME_TRAILING_STOPWORDS = {
    "and",
    "at",
    "on",
    "for",
    "my",
    "the",
    "to",
    "is",
    "am",
    "i",
    "email",
    "date",
    "time",
    "please",
    "would",
    "like",
}

# Words that indicate the text is a sentence rather than a person's name. Used
# to avoid mistaking a whole reply such as "I would like to book" for a name.
_NON_NAME_WORDS = {
    "i",
    "you",
    "we",
    "me",
    "my",
    "to",
    "would",
    "like",
    "want",
    "need",
    "book",
    "booking",
    "interview",
    "schedule",
    "appointment",
    "meeting",
    "please",
    "can",
    "could",
    "should",
    "hi",
    "hello",
    "hey",
    "the",
    "a",
    "an",
    "and",
    "at",
    "on",
    "for",
    "of",
    "is",
    "am",
    "are",
    "it",
    "that",
    "this",
}


# --------------------------------------------------------------------- Helpers
def normalize_time(value: str) -> str | None:
    """Normalise a user supplied time to 24h ``"HH:MM"``.

    Accepts ``"14:30"``, ``"2:30 pm"``, ``"2pm"`` and ``"9 am"``.

    Returns:
        The normalised time string or ``None`` if it cannot be parsed.
    """
    if not value:
        return None
    text = value.strip().lower()

    match = _TIME_RE.search(text)
    if match:
        hour = int(match.group(1))
        minute = int(match.group(2) or 0)
        meridiem = match.group(3).lower()
        if not 1 <= hour <= 12:
            return None
        if meridiem == "pm" and hour != 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return f"{hour:02d}:{minute:02d}"
        return None

    match = _CLOCK_RE.search(text)
    if match:
        hour, minute = int(match.group(1)), int(match.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return f"{hour:02d}:{minute:02d}"
    return None


def extract_time(text: str, *, lenient: bool = False) -> str | None:
    """Extract a time from ``text``.

    When ``lenient`` is ``True`` a bare hour (e.g. ``"2"``) is also accepted and
    interpreted in a working-hours friendly way (``2`` -> ``14:00``).
    """
    normalized = normalize_time(text)
    if normalized:
        return normalized

    if lenient:
        match = _BARE_HOUR_RE.search(text)
        if match:
            hour = int(match.group(1))
            if 1 <= hour <= 7:
                hour += 12  # "let's do 2" -> 14:00
            if 0 <= hour <= 23:
                return f"{hour:02d}:00"
    return None


def parse_date(text: str) -> date | None:
    """Extract a calendar date from free text.

    Supports ``today``/``tomorrow``, weekday names, and a number of explicit
    date formats.
    """
    if not text:
        return None
    lowered = text.lower()
    today = date.today()

    if "today" in lowered:
        return today
    if "tomorrow" in lowered:
        return today + timedelta(days=1)

    for index, weekday in enumerate(_WEEKDAYS):
        if weekday in lowered:
            days_ahead = (index - today.weekday()) % 7
            if days_ahead == 0:
                days_ahead = 7  # "Monday" on a Monday means next week
            return today + timedelta(days=days_ahead)

    for pattern in _DATE_PATTERNS:
        match = pattern.search(text)
        if match:
            try:
                parsed = date_parser.parse(match.group(0), fuzzy=True).date()
                return parsed
            except (ValueError, OverflowError):
                continue
    return None


def extract_email(text: str) -> str | None:
    """Return the first email address found in ``text``."""
    match = _EMAIL_RE.search(text)
    return match.group(0).strip() if match else None


def _clean_name(candidate: str) -> str | None:
    """Trim filler words and punctuation from a captured name candidate."""
    words = re.split(r"\s+", candidate.strip())
    while words and words[-1].lower().strip(",.") in _NAME_TRAILING_STOPWORDS:
        words.pop()
    name = " ".join(words).strip(" .,")
    if 1 <= len(name) <= 80 and not any(char.isdigit() for char in name):
        return name
    return None


def extract_name(text: str) -> str | None:
    """Extract a name from phrases such as ``"my name is Jane Doe"``."""
    for pattern in _NAME_PATTERNS:
        match = pattern.search(text)
        if match:
            cleaned = _clean_name(match.group(1))
            if cleaned:
                return cleaned
    return None


def _coerce_field(field: str, text: str) -> str | None:
    """Interpret ``text`` as the value for ``field`` (used while awaiting)."""
    if field == "name":
        extracted = extract_name(text)
        if extracted:
            return extracted
        # Fall back to treating the whole reply as a name, but only when it
        # actually looks like a name (short and free of sentence words).
        candidate = _clean_name(text)
        if candidate is None:
            return None
        words = candidate.lower().split()
        if len(words) > 4 or any(word in _NON_NAME_WORDS for word in words):
            return None
        return candidate
    if field == "email":
        return extract_email(text)
    if field == "preferred_date":
        parsed = parse_date(text)
        return parsed.isoformat() if parsed else None
    if field == "preferred_time":
        return extract_time(text, lenient=True)
    return None


def _validate_email(value: str) -> bool:
    try:
        _EMAIL_ADAPTER.validate_python(value)
        return True
    except ValidationError:
        return False


def validate_draft_fields(
    draft: "BookingDraft", settings: Settings
) -> dict[str, str]:
    """Return a mapping of ``field -> error`` for invalid present fields."""
    errors: dict[str, str] = {}

    if draft.name is not None and not draft.name.strip():
        errors["name"] = "the name looks empty"

    if draft.email is not None and not _validate_email(draft.email):
        errors["email"] = "that doesn't look like a valid email address"

    if draft.preferred_date is not None:
        try:
            parsed = date.fromisoformat(draft.preferred_date)
            if parsed < date.today():
                errors["preferred_date"] = "the date is in the past"
        except ValueError:
            errors["preferred_date"] = "the date format is invalid"

    if draft.preferred_time is not None:
        normalized = normalize_time(draft.preferred_time)
        if normalized is None:
            errors["preferred_time"] = "the time format is invalid"
        else:
            hour = int(normalized.split(":")[0])
            if not settings.booking_open_hour <= hour < settings.booking_close_hour:
                errors["preferred_time"] = (
                    f"we can only book between {settings.booking_open_hour}:00 and "
                    f"{settings.booking_close_hour}:00"
                )

    return errors


@dataclass
class BookingDraft:
    """In-progress booking kept in Redis until it is complete."""

    name: str | None = None
    email: str | None = None
    preferred_date: str | None = None  # ISO date string
    preferred_time: str | None = None  # "HH:MM"
    awaiting: str | None = None

    def missing_fields(self) -> list[str]:
        """Required fields that are still empty, in canonical order."""
        return [field for field in REQUIRED_FIELDS if not getattr(self, field)]

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> "BookingDraft":
        data = json.loads(raw)
        return cls(**{key: data.get(key) for key in cls.__dataclass_fields__})


@dataclass
class BookingOutcome:
    """Result of a conversational booking turn."""

    status: str  # "awaiting_info" | "confirmed"
    reply: str
    missing_fields: list[str]
    booking: Booking | None = None


class BookingService:
    """Conversational + structured interview booking."""

    def __init__(
        self,
        *,
        llm: BaseLLM,
        redis_client: "redis.Redis",
        settings: Settings,
    ) -> None:
        self._llm = llm
        self._redis = redis_client
        self._settings = settings
        self._draft_prefix = f"{settings.redis_key_prefix}:booking"
        self._draft_ttl = settings.conversation_ttl_seconds

    # --------------------------------------------------------------- Draft I/O
    def _draft_key(self, session_id: str) -> str:
        return f"{self._draft_prefix}:{session_id}"

    def _load_draft(self, session_id: str) -> BookingDraft:
        raw = self._redis.get(self._draft_key(session_id))
        if not raw:
            return BookingDraft()
        try:
            return BookingDraft.from_json(raw)
        except (ValueError, TypeError):
            logger.warning("Discarding malformed booking draft for %s", session_id)
            return BookingDraft()

    def _save_draft(self, session_id: str, draft: BookingDraft) -> None:
        self._redis.set(self._draft_key(session_id), draft.to_json(), ex=self._draft_ttl)

    def _clear_draft(self, session_id: str) -> None:
        self._redis.delete(self._draft_key(session_id))

    # -------------------------------------------------------------- Extraction
    @staticmethod
    def _update_from_text(draft: BookingDraft, text: str) -> None:
        """Fill any empty draft field that can be extracted from ``text``."""
        if not draft.email:
            email = extract_email(text)
            if email:
                draft.email = email

        if not draft.name:
            name = extract_name(text)
            if name:
                draft.name = name

        if not draft.preferred_date:
            parsed = parse_date(text)
            if parsed:
                draft.preferred_date = parsed.isoformat()

        if not draft.preferred_time:
            time_value = extract_time(text)
            if time_value:
                draft.preferred_time = time_value

    @staticmethod
    def _apply_awaiting(draft: BookingDraft, text: str) -> str | None:
        """If the assistant asked for a field, interpret ``text`` as that field.

        Returns the error message for that field when the value is invalid.
        """
        field = draft.awaiting
        if not field or getattr(draft, field):
            return None

        value = _coerce_field(field, text)
        if value is None:
            return f"I couldn't understand that {field.replace('_', ' ')}."
        setattr(draft, field, value)
        return None

    # ------------------------------------------------------------- Persistence
    def _find_duplicate(self, db: Session, draft: BookingDraft) -> Booking | None:
        """Return an existing active booking matching the draft slot, if any."""
        stmt = select(Booking).where(
            func.lower(Booking.email) == (draft.email or "").lower(),
            Booking.preferred_date == date.fromisoformat(draft.preferred_date or ""),
            Booking.preferred_time == draft.preferred_time,
            Booking.status == "confirmed",
        )
        return db.execute(stmt).scalars().first()

    def _create_booking(
        self, db: Session, draft: BookingDraft, session_id: str | None
    ) -> Booking:
        booking = Booking(
            name=(draft.name or "").strip(),
            email=(draft.email or "").strip(),
            preferred_date=date.fromisoformat(draft.preferred_date or ""),
            preferred_time=draft.preferred_time or "",
            status="confirmed",
            session_id=session_id,
        )
        db.add(booking)
        db.commit()
        db.refresh(booking)
        return booking

    # ------------------------------------------------------------- Reply text
    def _template_reply(
        self,
        draft: BookingDraft,
        missing: list[str],
        error: tuple[str, str] | None,
    ) -> str:
        """Deterministic fallback reply used when the LLM is unavailable."""
        greeting = f"Thanks {draft.name}!" if draft.name else "Sure!"
        if error is not None:
            field, message = error
            return (
                f"{greeting} {message.capitalize()}? "
                f"Please provide your {field.replace('_', ' ')} again."
            )
        if missing:
            field = missing[0]
            return f"{greeting} {_FIELD_PROMPTS[field]}"
        return ""

    def _generate_reply(
        self,
        draft: BookingDraft,
        missing: list[str],
        error: tuple[str, str] | None,
    ) -> str:
        """Ask the LLM to phrase the next assistant message (with fallback)."""
        fallback = self._template_reply(draft, missing, error)
        if not self._llm.health():
            return fallback

        state = {
            "collected": {
                "name": draft.name,
                "email": draft.email,
                "preferred_date": draft.preferred_date,
                "preferred_time": draft.preferred_time,
            },
            "missing_fields": missing,
            "validation_error": {"field": error[0], "message": error[1]} if error else None,
        }
        system = (
            "You are an interview scheduling assistant. Based on the structured "
            "state, write ONE short, friendly message to the candidate. If there "
            "is a validation error, politely ask them to re-provide that field. "
            "Otherwise ask for the first missing field. Do not invent data and do "
            "not confirm the booking yet. Respond with plain text only."
        )
        try:
            reply = self._llm.generate(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(state)},
                ],
                temperature=0.4,
                max_tokens=200,
            )
        except Exception:  # noqa: BLE001 - never fail a booking on LLM issues
            logger.warning("LLM reply generation failed; using template.", exc_info=True)
            return fallback

        return reply.strip() or fallback

    # ------------------------------------------------------------------- Turns
    def handle_message(
        self, db: Session, *, session_id: str, message: str
    ) -> BookingOutcome:
        """Process one conversational turn and advance the booking flow."""
        draft = self._load_draft(session_id)
        text = message.strip()

        # 1. Try to interpret the message as the field the assistant last asked for.
        awaiting_error: str | None = self._apply_awaiting(draft, text)

        # 2. Also opportunistically extract any other fields present.
        self._update_from_text(draft, text)

        # 3. Validate what we have. Invalid values are cleared so the user is
        #    asked to provide them again.
        field_errors = validate_draft_fields(draft, self._settings)
        if awaiting_error and draft.awaiting:
            field_errors[draft.awaiting] = awaiting_error
        for field in field_errors:
            setattr(draft, field, None)

        missing = draft.missing_fields()

        # 4. If everything is present and valid -> persist (or return existing).
        if not missing:
            existing = self._find_duplicate(db, draft)
            if existing is not None:
                self._clear_draft(session_id)
                return BookingOutcome(
                    status="confirmed",
                    reply=(
                        f"You already have an interview booked for "
                        f"{existing.preferred_date} at {existing.preferred_time} "
                        f"(booking {existing.id}). I've kept the existing booking."
                    ),
                    missing_fields=[],
                    booking=existing,
                )

            booking = self._create_booking(db, draft, session_id)
            self._clear_draft(session_id)
            return BookingOutcome(
                status="confirmed",
                reply=(
                    f"Thanks {booking.name}! Your interview is booked for "
                    f"{booking.preferred_date} at {booking.preferred_time}. "
                    f"Your booking reference is {booking.id}."
                ),
                missing_fields=[],
                booking=booking,
            )

        # 5. Otherwise keep asking. The next question targets the first missing
        #    field (canonical order); a validation error is surfaced only when it
        #    belongs to that same field.
        target = missing[0]
        draft.awaiting = target
        error: tuple[str, str] | None = (
            (target, field_errors[target]) if target in field_errors else None
        )

        reply = self._generate_reply(draft, missing, error)
        self._save_draft(session_id, draft)

        return BookingOutcome(
            status="awaiting_info",
            reply=reply,
            missing_fields=missing,
            booking=None,
        )

    # -------------------------------------------------- Structured (non-chat)
    def create_booking(
        self, db: Session, payload: BookingCreate, *, session_id: str | None = None
    ) -> tuple[Booking, bool]:
        """Create a booking from fully structured data.

        Returns:
            A tuple ``(booking, created)`` where ``created`` is ``False`` when an
            identical booking already existed (idempotent behaviour).
        """
        draft = BookingDraft(
            name=payload.name,
            email=str(payload.email),
            preferred_date=payload.preferred_date.isoformat(),
            preferred_time=payload.preferred_time,
        )
        field_errors = validate_draft_fields(draft, self._settings)
        if field_errors:
            raise BookingValidationError("; ".join(field_errors.values()))

        existing = self._find_duplicate(db, draft)
        if existing is not None:
            return existing, False

        booking = self._create_booking(db, draft, session_id)
        if payload.notes:
            booking.notes = payload.notes
            db.commit()
            db.refresh(booking)
        return booking, True

    # ----------------------------------------------------------------- Queries
    def list_bookings(
        self, db: Session, *, skip: int = 0, limit: int = 100
    ) -> list[Booking]:
        """Return persisted bookings, newest first."""
        stmt = (
            select(Booking)
            .order_by(Booking.created_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(db.execute(stmt).scalars().all())

    def get_booking(self, db: Session, booking_id: str) -> Booking:
        """Fetch a booking by id or raise :class:`NotFoundError`."""
        booking = db.get(Booking, booking_id)
        if booking is None:
            raise NotFoundError(f"Booking '{booking_id}' not found.")
        return booking
