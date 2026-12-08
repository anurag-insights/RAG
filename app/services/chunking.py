"""Text chunking strategies.

Two strategies are provided, selectable per ingestion request:

* ``fixed``     - split into fixed-size windows with configurable overlap.
* ``recursive`` - recursively split on a hierarchy of separators (paragraphs,
  then lines, then sentences, ...) and merge the pieces into chunks that stay
  within ``chunk_size`` while preserving as much structure as possible.
"""

from __future__ import annotations

from app.core.exceptions import AppError

# Separator hierarchy used by the recursive splitter, ordered from the most
# semantically meaningful boundary to the least meaningful one.
DEFAULT_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    ". ",
    "! ",
    "? ",
    "; ",
    ", ",
    " ",
    "",
)


class ChunkingError(AppError):
    """Raised when chunking parameters are invalid."""

    status_code = 422


def _validate_params(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ChunkingError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ChunkingError("chunk_overlap must be greater than or equal to 0.")
    if chunk_overlap >= chunk_size:
        raise ChunkingError("chunk_overlap must be smaller than chunk_size.")


def fixed_size_chunk(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split ``text`` into fixed-size character windows with overlap.

    Args:
        text: The source text.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of characters shared between adjacent chunks.

    Returns:
        A list of non-empty, stripped chunks.
    """
    _validate_params(chunk_size, chunk_overlap)
    text = text.strip()
    if not text:
        return []

    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    length = len(text)
    start = 0

    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start += step

    return chunks


def _recursive_split(
    text: str, separators: tuple[str, ...], chunk_size: int
) -> list[str]:
    """Recursively break ``text`` into pieces no larger than ``chunk_size``."""
    if len(text) <= chunk_size or not separators:
        return [text]

    separator, remaining = separators[0], separators[1:]

    if separator == "":
        # Last resort: hard character split.
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(separator)
    pieces: list[str] = []
    last_index = len(parts) - 1

    for index, part in enumerate(parts):
        # Re-attach the separator so no information is lost.
        piece = part + (separator if index < last_index else "")
        if not piece:
            continue
        if len(piece) > chunk_size:
            pieces.extend(_recursive_split(piece, remaining, chunk_size))
        else:
            pieces.append(piece)

    return pieces


def _merge_pieces(
    pieces: list[str], chunk_size: int, chunk_overlap: int
) -> list[str]:
    """Greedily merge small pieces into chunks, adding overlap between them."""
    chunks: list[str] = []
    current = ""

    for piece in pieces:
        if not piece:
            continue
        if current and len(current) + len(piece) > chunk_size:
            chunks.append(current)
            tail = current[-chunk_overlap:] if chunk_overlap > 0 else ""
            candidate = tail + piece
            current = candidate if len(candidate) <= chunk_size else piece
        else:
            current += piece

    if current:
        chunks.append(current)

    return [chunk.strip() for chunk in chunks if chunk.strip()]


def recursive_character_chunk(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: tuple[str, ...] = DEFAULT_SEPARATORS,
) -> list[str]:
    """Split ``text`` using a recursive character-based strategy.

    The text is first broken on the highest-priority separator that keeps the
    pieces under ``chunk_size``; pieces that are still too large are split
    further on the next separator. The resulting pieces are then merged back
    into chunks that respect ``chunk_size`` and share ``chunk_overlap``
    characters with their neighbours.
    """
    _validate_params(chunk_size, chunk_overlap)
    text = text.strip()
    if not text:
        return []

    pieces = _recursive_split(text, separators, chunk_size)
    return _merge_pieces(pieces, chunk_size, chunk_overlap)


def chunk_text(
    text: str,
    strategy: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Chunk ``text`` using the requested strategy.

    Args:
        text: Source text.
        strategy: Either ``"fixed"`` or ``"recursive"``.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Character overlap between chunks.

    Raises:
        ChunkingError: If the strategy or parameters are invalid.
    """
    normalized = strategy.strip().lower()
    if normalized == "fixed":
        return fixed_size_chunk(text, chunk_size, chunk_overlap)
    if normalized == "recursive":
        return recursive_character_chunk(text, chunk_size, chunk_overlap)
    raise ChunkingError(
        f"Unknown chunk strategy '{strategy}'. Expected 'fixed' or 'recursive'."
    )
