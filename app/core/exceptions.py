"""Domain-level exceptions and FastAPI exception handlers.

Keeping the error taxonomy in one place makes the HTTP layer thin and keeps
service code free from framework specifics.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base class for all recoverable application errors."""

    status_code: int = status.HTTP_400_BAD_REQUEST

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class DocumentProcessingError(AppError):
    """Raised when a document cannot be read or parsed."""

    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY


class UnsupportedFileTypeError(AppError):
    """Raised when an uploaded file is not a supported document type."""

    status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE


class NoExtractableTextError(DocumentProcessingError):
    """Raised when a document yields no usable text."""


class VectorStoreError(AppError):
    """Raised when the vector database interaction fails."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE


class EmbeddingError(AppError):
    """Raised when embedding generation fails."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE


class LLMError(AppError):
    """Raised when the LLM provider call fails."""

    status_code = status.HTTP_502_BAD_GATEWAY


class MemoryStoreError(AppError):
    """Raised when the conversation memory backend fails."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE


class BookingValidationError(AppError):
    """Raised when booking information fails validation."""

    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY


class NotFoundError(AppError):
    """Raised when a requested resource does not exist."""

    status_code = status.HTTP_404_NOT_FOUND


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers on the FastAPI application."""

    @app.exception_handler(AppError)
    async def _handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        logger.warning("Application error: %s", exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.__class__.__name__, "detail": exc.message},
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"error": "ValidationError", "detail": exc.errors()},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(
        _: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": "HTTPError", "detail": exc.detail},
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception", exc_info=exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "InternalServerError", "detail": "Unexpected error."},
        )
