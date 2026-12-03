"""Frozen Pydantic v2 DTOs shared across Backend, Worker, AI, and Frontend."""

from __future__ import annotations

import re
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, field_serializer

from src.shared.enums import ErrorCode, TaskStatus

USER_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{3,32}$")


def format_utc_z(dt: datetime | None) -> str | None:
    """Serialize datetimes consistently as UTC ISO-8601 with trailing 'Z'."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    else:
        dt = dt.astimezone(UTC)
    return dt.isoformat().replace("+00:00", "Z")


class ErrorDetail(BaseModel):
    code: ErrorCode
    message: str
    detail: str | None = None


class ErrorOut(BaseModel):
    error: ErrorDetail


class HealthOut(BaseModel):
    status: str = "ok"
    db: str = "ok"
    default_model: str


class ModelMeta(BaseModel):
    model_key: str
    display_name: str
    model_version: str
    num_classes: int = Field(ge=1)
    supports_gradcam: bool
    domain: str


class ModelsListOut(BaseModel):
    models: list[ModelMeta]


class TopKItem(BaseModel):
    label: str
    label_zh: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)


class PredictResult(BaseModel):
    model_key: str
    model_version: str
    predicted_label: str
    predicted_label_zh: str | None = None
    crop_name: str | None = None
    is_healthy: bool | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    top1_top2_margin: float = Field(ge=0.0, le=1.0)
    needs_review: bool
    top_k: list[TopKItem] = Field(default_factory=list)
    advice: str | None = None
    heatmap_generated: bool = False
    inference_ms: int = Field(ge=0)


class TaskSnapshot(BaseModel):
    """Detached immutable task payload handed from DB queue to Worker runner."""

    model_config = ConfigDict(frozen=True)

    task_id: str
    user_id: str
    model_key: str
    image_rel_path: str


class TaskOut(BaseModel):
    task_id: str
    user_id: str
    status: TaskStatus
    model_key: str
    model_version: str | None = None
    original_filename: str
    image_url: str
    heatmap_url: str | None = None
    predicted_label: str | None = None
    predicted_label_zh: str | None = None
    crop_name: str | None = None
    is_healthy: bool | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    top1_top2_margin: float | None = Field(default=None, ge=0.0, le=1.0)
    needs_review: bool | None = None
    top_k: list[TopKItem] = Field(default_factory=list)
    advice: str | None = None
    corrected_label: str | None = None
    corrected_at: datetime | None = None
    error_code: ErrorCode | None = None
    error_message: str | None = None
    inference_ms: int | None = Field(default=None, ge=0)
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    updated_at: datetime

    @field_serializer("corrected_at", "created_at", "started_at", "finished_at", "updated_at")
    def _serialize_dt(self, value: datetime | None) -> str | None:
        return format_utc_z(value)


class TaskListOut(BaseModel):
    items: list[TaskOut] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)


class LabelPatchIn(BaseModel):
    corrected_label: str = Field(min_length=1, max_length=256)


class DeleteTaskOut(BaseModel):
    deleted: bool = True
    task_id: str


class TopLabelStat(BaseModel):
    label: str
    label_zh: str | None = None
    count: int = Field(ge=0)


class UserStatsOut(BaseModel):
    total: int = Field(ge=0)
    by_status: dict[str, int] = Field(default_factory=dict)
    healthy_count: int = Field(ge=0)
    diseased_count: int = Field(ge=0)
    pending_review_count: int = Field(ge=0)
    corrected_count: int = Field(ge=0)
    top_labels: list[TopLabelStat] = Field(default_factory=list)
