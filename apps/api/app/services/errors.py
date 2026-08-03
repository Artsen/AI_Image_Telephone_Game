class AppError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.code = code
        self.safe_message = message
        self.status_code = status_code


ERROR_STATUS = {
    "validation_error": 422,
    "unsupported_image": 415,
    "missing_api_key": 401,
    "provider_authentication": 401,
    "rate_limit": 429,
    "timeout": 504,
    "provider_service": 502,
    "storage_failure": 500,
    "database_failure": 500,
    "not_found": 404,
    "run_active": 409,
    "export_active": 409,
    "export_incomplete": 409,
    "capability_unavailable": 409,
    "source_missing": 409,
    "invalid_transition": 409,
    "step_not_retryable": 409,
    "step_conflict": 409,
    "budget_below_spend": 422,
    "unsupported_pricing": 422,
    "export_empty": 422,
    "export_frame_count": 422,
    "export_limit": 422,
    "storage_limit": 422,
    "mock_failure": 502,
    "unknown_failure": 500,
}


def public_error(code: str, message: str) -> AppError:
    return AppError(code, message, ERROR_STATUS.get(code, 500))
