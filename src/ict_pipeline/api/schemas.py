"""Versioned HTTP error envelope."""

from ..inspection.contracts import Contract


class ErrorInfo(Contract):
    code: str
    message: str


class ErrorResponse(Contract):
    request_id: str
    error: ErrorInfo
