"""Unit tests for the chunking strategies."""

from __future__ import annotations

import pytest

from app.services.chunking import (
    ChunkingError,
    chunk_text,
    fixed_size_chunk,
    recursive_character_chunk,
)


def test_fixed_size_respects_chunk_size() -> None:
    text = "abcdefghij" * 10  # 100 characters
    chunks = fixed_size_chunk(text, chunk_size=30, chunk_overlap=10)

    assert chunks, "expected at least one chunk"
    assert all(len(chunk) <= 30 for chunk in chunks)
    # step = 30 - 10 = 20 -> starts at 0, 20, 40, 60, 80
    assert len(chunks) == 5


def test_fixed_size_overlap_is_shared() -> None:
    text = "0123456789" * 3  # 30 characters
    chunks = fixed_size_chunk(text, chunk_size=12, chunk_overlap=4)
    assert len(chunks) >= 2
    # The last `overlap` characters of a chunk reappear at the start of the next.
    assert chunks[0][-4:] == chunks[1][:4]


def test_fixed_size_empty_input() -> None:
    assert fixed_size_chunk("   ", chunk_size=10, chunk_overlap=0) == []


def test_recursive_splits_large_text() -> None:
    paragraph = "This is a sentence about onboarding. " * 20
    chunks = recursive_character_chunk(paragraph, chunk_size=100, chunk_overlap=10)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_recursive_keeps_short_text_whole() -> None:
    text = "Short text."
    assert recursive_character_chunk(text, chunk_size=100, chunk_overlap=0) == [text]


def test_invalid_parameters_raise() -> None:
    with pytest.raises(ChunkingError):
        fixed_size_chunk("abc", chunk_size=10, chunk_overlap=10)
    with pytest.raises(ChunkingError):
        fixed_size_chunk("abc", chunk_size=0, chunk_overlap=0)


def test_unknown_strategy_raises() -> None:
    with pytest.raises(ChunkingError):
        chunk_text("abc", "does-not-exist", 10, 0)


def test_chunk_text_dispatches() -> None:
    text = "word " * 100
    assert chunk_text(text, "fixed", 50, 5)
    assert chunk_text(text, "recursive", 50, 5)
