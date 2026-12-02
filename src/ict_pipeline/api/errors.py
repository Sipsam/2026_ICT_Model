"""Stable error codes and public messages for the HTTP interface."""

from fastapi.responses import JSONResponse

from .schemas import ErrorInfo, ErrorResponse

ERRORS: dict[str, tuple[int, str]] = {
    "authentication_required": (401, "Sign in to continue."),
    "invalid_credentials": (401, "The username or password is incorrect."),
    "permission_denied": (403, "Your role does not permit this action."),
    "csrf_required": (403, "Refresh the page and retry the request."),
    "account_pending": (403, "An administrator must approve this account."),
    "account_rejected": (403, "The registration was rejected."),
    "account_disabled": (403, "This account has been disabled."),
    "password_change_required": (403, "Change the temporary password before continuing."),
    "password_verification_failed": (403, "The current password is incorrect."),
    "invalid_password": (422, "Use a different password of 15 to 128 characters."),
    "username_conflict": (409, "The username is already in use."),
    "account_conflict": (409, "The account does not support this operation in its current state."),
    "last_administrator": (409, "At least one active administrator is required."),
    "auth_rate_limited": (429, "Too many authentication requests. Retry later."),
    "auth_busy": (429, "Authentication is busy. Retry shortly."),
    "malformed_request": (400, "Send a complete multipart form with the documented fields."),
    "unauthorized": (401, "Supply a valid bearer token."),
    "local_access_required": (403, "Use a loopback connection and a loopback Host header."),
    "proxy_access_required": (403, "Use the configured HTTPS proxy and same-origin requests."),
    "not_found": (404, "The requested resource was not found."),
    "model_not_found": (404, "The selected model is not configured."),
    "inspection_not_found": (404, "The inspection is unknown or has expired."),
    "inspection_image_unavailable": (404, "The original inspection image is unavailable."),
    "method_not_allowed": (405, "The HTTP method is not supported for this resource."),
    "upload_timeout": (408, "The upload did not finish within the configured time."),
    "request_too_large": (413, "The multipart request exceeds the configured byte limit."),
    "image_too_large": (413, "The image exceeds the configured byte limit."),
    "image_dimensions_exceeded": (413, "The decoded image exceeds the configured dimension or pixel limit."),
    "unsupported_image_format": (415, "Send a JPEG or PNG image."),
    "unsupported_media_type": (415, "Use multipart/form-data with image/jpeg or image/png uploads."),
    "invalid_request": (422, "The request does not match the documented schema or batch limits."),
    "invalid_image": (422, "Send a valid single-frame JPEG or PNG matching its MIME type and image limits."),
    "dimension_mismatch": (422, "Image dimensions differ from expected_size."),
    "import_busy": (429, "A spreadsheet is being processed. Retry later."),
    "busy": (429, "The inspection API is busy. Retry later."),
    "internal_error": (500, "The request could not be completed."),
    "prediction_failed": (500, "The selected model could not complete the inspection."),
    "model_unavailable": (503, "The selected model could not be initialized."),
    "bundle_not_ready": (503, "The inspection bundle is unavailable."),
    "incompatible_bundle": (503, "The inspection bundle failed verification."),
    "model_initialization_failed": (503, "The inspection models could not be initialized."),
    "resource_exhaustion": (503, "Inspection exceeded the configured execution resources."),
    "storage_unavailable": (503, "The inspection store could not complete the operation."),
    "history_unavailable": (503, "The configured inspection store does not support history queries."),
    "idempotency_conflict": (409, "This key identifies a different request."),
    "code_conflict": (409, "The catalog code is already in use."),
    "review_conflict": (409, "The review changed. Retrieve the latest revision."),
    "plan_conflict": (409, "The import plan changed. Retrieve its status or preview again."),
    "import_expired": (410, "The import has expired."),
    "spreadsheet_limit": (413, "Reduce the spreadsheet row, column, cell or archive size."),
    "export_limit": (413, "Narrow the export filters and try again."),
    "unsupported_spreadsheet": (415, "Send a UTF-8 CSV or XLSX without macros or external links."),
    "invalid_spreadsheet": (422, "The spreadsheet could not be parsed."),
    "spreadsheet_formula": (422, "Replace spreadsheet formulas with values."),
    "invalid_mapping": (422, "Select an available sheet, column and timezone."),
    "invalid_catalog": (422, "Use an active product and process."),
    "invalid_date_range": (422, "Use an increasing date range of up to 366 local days."),
    "invalid_cursor": (422, "Use the cursor returned for these filters."),
    "review_note_required": (422, "Explain the change from the original decision."),
    "inference_timeout": (504, "Inspection exceeded its configured processing deadline."),
}


class APIError(Exception):
    def __init__(self, code: str, *, retry_after: int = 1) -> None:
        self.retry_after = retry_after
        self.code = code
        self.status, message = ERRORS[code]
        self.info = ErrorInfo(code=code, message=message)
        super().__init__(code)

    def response(self, request_id: str, *, headers: dict[str, str] | None = None) -> JSONResponse:
        headers = dict(headers or {})
        if self.code == "unauthorized":
            headers["WWW-Authenticate"] = "Bearer"
        elif self.status == 429:
            headers["Retry-After"] = str(self.retry_after)
        return JSONResponse(
            status_code=self.status, headers=headers,
            content=ErrorResponse(request_id=request_id, error=self.info).model_dump(mode="json"),
        )
