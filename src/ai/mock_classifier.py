"""Deterministic mock classifier for M1A end-to-end integration without PyTorch weights.

Enabled only when USE_MOCK_MODEL=1. Never use in final evaluation or course grading.
"""

from __future__ import annotations

import hashlib
import os
import struct
import time
import zlib
from pathlib import Path

from src.ai.base import BaseImageClassifier, InferenceExecutionError, compute_needs_review
from src.shared.catalog import get_model_labels
from src.shared.config import Settings, get_settings
from src.shared.schemas import PredictResult, TopKItem


def _write_minimal_png(path: Path, *, low_confidence: bool) -> None:
    """Write a tiny valid 64x64 RGB PNG atomically without external dependencies."""
    width, height = 64, 64
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # PNG filter type None
        for x in range(width):
            dist = ((x - 32) ** 2 + (y - 32) ** 2) ** 0.5
            heat = max(0, min(255, int(255 - dist * 7)))
            if low_confidence:
                rows.extend((heat, heat // 2, 40))
            else:
                rows.extend((heat, 40, max(0, 200 - heat)))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(rows)))
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_bytes(png_bytes)
    os.replace(tmp_path, path)


class MockImageClassifier(BaseImageClassifier):
    """Fast deterministic stub classifier matching the 38-class plant_resnet50 catalog."""

    model_key = "plant_resnet50"
    model_version = "mock-plant-resnet50@dev"
    supports_gradcam = True

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._labels: list[str] = []
        self._loaded = False

    def load(self) -> None:
        self._labels = get_model_labels(self.model_key)
        self._loaded = True

    def get_labels(self) -> list[str]:
        if not self._loaded:
            self.load()
        return list(self._labels)

    def predict(
        self,
        image_path: Path,
        heatmap_output_path: Path | None = None,
        top_k: int = 3,
    ) -> PredictResult:
        if not self._loaded:
            self.load()
        if not image_path.is_file():
            raise InferenceExecutionError(f"Image file not found: {image_path}")

        t0 = time.perf_counter()
        digest = hashlib.sha256(image_path.read_bytes()).digest()
        primary_idx = digest[0] % len(self._labels)
        second_idx = (primary_idx + 1) % len(self._labels)
        third_idx = (primary_idx + 2) % len(self._labels)

        # Trigger low-confidence triage branch deterministically for filenames
        # containing 'uncertain' or ~25% of arbitrary files for M1A test coverage.
        force_uncertain = "uncertain" in image_path.name.lower() or (digest[1] % 4 == 0)
        if force_uncertain:
            probs = (0.58, 0.29, 0.13)
        else:
            probs = (0.91, 0.06, 0.03)

        candidates = (
            (self._labels[primary_idx], probs[0]),
            (self._labels[second_idx], probs[1]),
            (self._labels[third_idx], probs[2]),
        )[: max(1, top_k)]

        top1_label, top1_conf = candidates[0]
        top2_conf = candidates[1][1] if len(candidates) > 1 else 0.0
        margin = round(max(0.0, top1_conf - top2_conf), 4)
        needs_review = compute_needs_review(
            confidence=top1_conf,
            top1_top2_margin=margin,
            confidence_threshold=self._settings.review_confidence_threshold,
            margin_threshold=self._settings.review_margin_threshold,
        )

        crop_raw, _, cond_raw = top1_label.partition("___")
        is_healthy = cond_raw.lower() == "healthy"
        label_zh = f"[Mock] {crop_raw} - {cond_raw}"

        heatmap_generated = False
        if heatmap_output_path is not None:
            _write_minimal_png(heatmap_output_path, low_confidence=needs_review)
            heatmap_generated = True

        elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
        return PredictResult(
            model_key=self.model_key,
            model_version=self.model_version,
            predicted_label=top1_label,
            predicted_label_zh=label_zh,
            crop_name=crop_raw,
            is_healthy=is_healthy,
            confidence=top1_conf,
            top1_top2_margin=margin,
            needs_review=needs_review,
            top_k=[
                TopKItem(label=lbl, label_zh=f"[Mock] {lbl}", confidence=conf)
                for lbl, conf in candidates
            ],
            advice="Mock 联调建议：正式验收请关闭 USE_MOCK_MODEL 并使用真实 ResNet50 权重。",
            heatmap_generated=heatmap_generated,
            inference_ms=elapsed_ms,
        )
