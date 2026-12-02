"""Display-safe application CLI diagnostics."""

from pydantic import ValidationError


class DatabaseError(RuntimeError):
    """A database operation with an actionable, public error message."""


def display_error(exc: Exception) -> str:
    if isinstance(exc, ImportError):
        return "Install the application dependencies with .[app]."
    if isinstance(exc, ValidationError):
        messages = [error["msg"] for error in exc.errors(include_input=False)]
        return "Invalid application configuration. " + " ".join(messages)
    if isinstance(exc, DatabaseError):
        return str(exc)
    return f"Application operation failed ({type(exc).__name__}). Check root permissions and database revision."
