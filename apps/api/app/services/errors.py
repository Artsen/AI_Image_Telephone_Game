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
    "operation_limit": 422,
    "context_not_allowed": 422,
    "context_required": 422,
    "context_not_owned": 422,
    "context_invalid": 422,
    "prompt_improvement_invalid": 422,
    "prompt_unavailable": 409,
    "purpose_mismatch": 409,
    "phase_immutable": 409,
    "phase_conflict": 409,
    "step_retry_required": 409,
    "candidate_batch_active": 409,
    "candidate_retry_empty": 409,
    "candidate_selection_invalid": 409,
    "candidate_phase_conflict": 409,
    "candidate_phase_required": 422,
    "candidate_source_unavailable": 409,
    "candidate_branch_unavailable": 409,
    "invalid_branch_source": 409,
    "estimated_budget_exceeded": 422,
    "mock_candidate_failure": 502,
    "prompt_rejected": 409,
    "prompt_accepted": 409,
    "prompt_provider_unavailable": 503,
    "prompt_provider_error": 502,
    "unknown_failure": 500,
}


def public_error(code: str, message: str) -> AppError:
    return AppError(code, message, ERROR_STATUS.get(code, 500))
