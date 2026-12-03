"""Pure-data model catalog loader (zero PyTorch dependency for FastAPI)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.shared.schemas import ModelMeta

CATALOG_PATH = Path(__file__).with_name("model_catalog.json")


@lru_cache(maxsize=1)
def _load_raw_catalog() -> dict[str, dict[str, Any]]:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    return {entry["model_key"]: entry for entry in raw.get("models", [])}


def list_model_metas() -> list[ModelMeta]:
    """Return metadata list for GET /api/v1/models without importing PyTorch."""
    result: list[ModelMeta] = []
    for entry in _load_raw_catalog().values():
        labels = entry.get("labels", [])
        result.append(
            ModelMeta(
                model_key=entry["model_key"],
                display_name=entry["display_name"],
                model_version=entry["model_version"],
                num_classes=len(labels),
                supports_gradcam=bool(entry.get("supports_gradcam", False)),
                domain=entry.get("domain", "general"),
            )
        )
    return result


def get_model_spec(model_key: str) -> dict[str, Any] | None:
    """Return raw catalog entry (repo_id, revision, files, labels) or None."""
    return _load_raw_catalog().get(model_key)


def is_valid_model_key(model_key: str) -> bool:
    return model_key in _load_raw_catalog()


def get_model_labels(model_key: str) -> list[str]:
    entry = _load_raw_catalog().get(model_key)
    if entry is None:
        return []
    return list(entry.get("labels", []))


def is_valid_label_for_model(model_key: str, label: str) -> bool:
    entry = _load_raw_catalog().get(model_key)
    if entry is None:
        return False
    return label in entry.get("labels", [])
