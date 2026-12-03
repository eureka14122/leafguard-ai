"""M0 contract verification tests for shared enums, schemas, catalog, and mock classifier."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.ai.mock_classifier import MockImageClassifier
from src.shared.catalog import (
    get_model_labels,
    get_model_spec,
    is_valid_label_for_model,
    is_valid_model_key,
    list_model_metas,
)
from src.shared.config import Settings
from src.shared.enums import ErrorCode, TaskStatus
from src.shared.schemas import USER_ID_PATTERN, ErrorDetail, ErrorOut, TaskOut


def test_model_catalog_has_pinned_plant_resnet50() -> None:
    metas = list_model_metas()
    assert len(metas) >= 1
    assert is_valid_model_key("plant_resnet50")
    assert not is_valid_model_key("unknown_model")

    spec = get_model_spec("plant_resnet50")
    assert spec is not None
    assert spec["revision"] == "61aa6c309c8e023f1cef5761254039254fddebed"
    assert len(spec["labels"]) == 38
    assert len(get_model_labels("plant_resnet50")) == 38

    # Spot-check tricky verbatim PlantVillage id2label spellings
    assert is_valid_label_for_model("plant_resnet50", "Corn_(maize)___Common_rust_")
    assert is_valid_label_for_model("plant_resnet50", "Pepper,_bell___Bacterial_spot")
    assert is_valid_label_for_model(
        "plant_resnet50", "Tomato___Spider_mites Two-spotted_spider_mite"
    )
    assert not is_valid_label_for_model("plant_resnet50", "Nonexistent___Label")


def test_settings_normalizes_paths_and_rejects_api_prefix(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "rel_data", api_base_url="http://127.0.0.1:8000/")
    assert settings.data_dir.is_absolute()
    assert settings.api_base_url == "http://127.0.0.1:8000"
    assert settings.api_v1_url == "http://127.0.0.1:8000/api/v1"
    assert settings.db_path == settings.data_dir / "app.db"

    with pytest.raises(ValueError):
        Settings(api_base_url="http://127.0.0.1:8000/api/v1")


def test_task_out_serializes_utc_z_and_error_out_contract() -> None:
    now = datetime(2026, 12, 10, 8, 0, 0, tzinfo=UTC)
    task = TaskOut(
        task_id="tsk_0123456789ab",
        user_id="user_alice",
        status=TaskStatus.QUEUED,
        model_key="plant_resnet50",
        original_filename="leaf.jpg",
        image_url="/api/v1/tasks/tsk_0123456789ab/image",
        created_at=now,
        updated_at=now,
    )
    dumped = task.model_dump(mode="json")
    assert dumped["task_id"] == "tsk_0123456789ab"
    assert dumped["created_at"].endswith("Z")
    assert "user_id=" not in dumped["image_url"]

    err = ErrorOut(
        error=ErrorDetail(
            code=ErrorCode.INVALID_FILE_TYPE,
            message="仅支持 JPG 或 PNG 图片",
            detail="invalid magic bytes",
        )
    )
    assert err.model_dump(mode="json")["error"]["code"] == "INVALID_FILE_TYPE"


def test_user_id_regex_rejects_path_traversal() -> None:
    assert USER_ID_PATTERN.match("user_alice")
    assert not USER_ID_PATTERN.match("../etc")
    assert not USER_ID_PATTERN.match("a")
    assert not USER_ID_PATTERN.match("user/bob")


def test_mock_classifier_produces_valid_result_and_heatmap(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", use_mock_model=True)
    classifier = MockImageClassifier(settings=settings)
    classifier.load()

    uncertain_img = tmp_path / "sample_uncertain.jpg"
    uncertain_img.write_bytes(b"fake-image-bytes-for-mock-test")
    heatmap_path = tmp_path / "heatmaps" / "sample_cam.png"

    result = classifier.predict(uncertain_img, heatmap_output_path=heatmap_path)
    assert result.predicted_label in classifier.get_labels()
    assert len(result.top_k) == 3
    assert result.needs_review is True
    assert result.heatmap_generated is True
    assert heatmap_path.is_file()
    assert heatmap_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
