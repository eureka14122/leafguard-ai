"""Shared status and error-code enumerations."""

from enum import StrEnum


class TaskStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class ErrorCode(StrEnum):
    # HTTP / API validation & client errors
    VALIDATION_ERROR = "VALIDATION_ERROR"
    INVALID_USER_ID = "INVALID_USER_ID"
    INVALID_FILE_TYPE = "INVALID_FILE_TYPE"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    INVALID_MODEL_KEY = "INVALID_MODEL_KEY"
    INVALID_LABEL = "INVALID_LABEL"
    TASK_NOT_FOUND = "TASK_NOT_FOUND"
    HEATMAP_NOT_AVAILABLE = "HEATMAP_NOT_AVAILABLE"
    TASK_RUNNING = "TASK_RUNNING"
    TASK_NOT_EDITABLE = "TASK_NOT_EDITABLE"
    METHOD_NOT_ALLOWED = "METHOD_NOT_ALLOWED"

    # Server / infrastructure errors
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"

    # Worker / inference persisted failure codes
    WORKER_INTERRUPTED = "WORKER_INTERRUPTED"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    INFERENCE_FAILED = "INFERENCE_FAILED"
