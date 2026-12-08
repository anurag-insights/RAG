"""Plain-text extraction from uploaded documents (PDF and TXT).

Only the extraction concerns live here; chunking, embedding and persistence are
handled by other services.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

from app.core.exceptions import (
    DocumentProcessingError,
    NoExtractableTextError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)

# File extensions we know how to read.
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".md"})

# Content types accepted by the upload endpoint.
SUPPORTED_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "application/pdf",
        "text/plain",
        "text/markdown",
        "application/octet-stream",  # browsers sometimes send this for .txt
    }
)


def resolve_extension(filename: str, content_type: str | None = None) -> str:
    """Determine the file extension to use for extraction.

    Preference is given to the filename extension, falling back to the MIME
    type when the filename has no usable suffix.

    Raises:
        UnsupportedFileTypeError: if neither source yields a supported type.
    """
    suffix = Path(filename).suffix.lower()
    if suffix in SUPPORTED_EXTENSIONS:
        return suffix

    mime_to_ext = {
        "application/pdf": ".pdf",
        "text/plain": ".txt",
        "text/markdown": ".md",
    }
    if content_type and content_type in mime_to_ext:
        return mime_to_ext[content_type]

    raise UnsupportedFileTypeError(
        f"Unsupported file type '{suffix or content_type}'. "
        f"Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}."
    )


def _extract_pdf(data: bytes) -> str:
    """Extract text from PDF bytes using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise DocumentProcessingError(
            "pypdf is required to read PDF files. Install it with 'pip install pypdf'."
        ) from exc

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            # Many "secured" PDFs only use an empty owner password.
            reader.decrypt("")
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:  # noqa: BLE001 - normalise library errors
        raise DocumentProcessingError(f"Failed to parse PDF: {exc}") from exc

    return "\n\n".join(pages)


def _extract_text_file(data: bytes) -> str:
    """Decode plain-text bytes, tolerating a few common encodings."""
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentProcessingError("Unable to decode text file with a known encoding.")


def extract_text(filename: str, data: bytes, content_type: str | None = None) -> str:
    """Extract the raw text from an uploaded document.

    Args:
        filename: Original file name (used to infer the type).
        data: Raw file bytes.
        content_type: Optional MIME type as a fallback type hint.

    Returns:
        The extracted text, stripped of leading/trailing whitespace.

    Raises:
        UnsupportedFileTypeError: for unsupported file types.
        DocumentProcessingError: if parsing fails.
        NoExtractableTextError: if the document contains no usable text.
    """
    if not data:
        raise NoExtractableTextError("The uploaded file is empty.")

    extension = resolve_extension(filename, content_type)

    if extension == ".pdf":
        text = _extract_pdf(data)
    else:  # .txt / .md
        text = _extract_text_file(data)

    text = text.strip()
    if not text:
        raise NoExtractableTextError(
            f"No extractable text found in '{filename}'. "
            "The file may be empty, scanned or image-only."
        )

    logger.debug("Extracted %d characters from %s", len(text), filename)
    return text
