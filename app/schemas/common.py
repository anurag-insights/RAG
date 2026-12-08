"""Shared / generic response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class MessageResponse(BaseModel):
    """Simple informational response."""

    message: str = Field(..., description="Human readable status message.")


class ErrorResponse(BaseModel):
    """Standard error envelope returned by the global exception handlers."""

    error: str = Field(..., description="Machine readable error name.")
    detail: Any = Field(..., description="Error detail (string or structured).")
