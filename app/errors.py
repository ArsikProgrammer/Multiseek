"""API error type with a stable JSON shape."""
from __future__ import annotations

from typing import Any


class ApiError(Exception):
    """An error that maps directly to an HTTP response for the platform."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details

    def payload(self) -> dict[str, Any]:
        body: dict[str, Any] = {"error": {"code": self.code, "message": self.message}}
        if self.details is not None:
            body["error"]["details"] = self.details
        return body


def bad_request(message: str, details: Any = None) -> ApiError:
    return ApiError(400, "invalid_request", message, details)


def unauthorized(message: str = "Missing or invalid access key") -> ApiError:
    return ApiError(401, "unauthorized", message)


def too_large(message: str, details: Any = None) -> ApiError:
    return ApiError(413, "payload_too_large", message, details)


def too_many_requests(message: str = "Rate limit exceeded") -> ApiError:
    return ApiError(429, "rate_limited", message)
