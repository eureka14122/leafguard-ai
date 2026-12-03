"""Abstract classifier interface and shared inference exceptions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.shared.schemas import PredictResult


class ModelUnavailableError(RuntimeError):
    """Raised when required model weights or local cache files are missing/corrupted."""


class InferenceExecutionError(RuntimeError):
    """Raised when an image fails preprocessing or model forward inference."""


def compute_needs_review(
    *,
    confidence: float,
    top1_top2_margin: float,
    confidence_threshold: float,
    margin_threshold: float,
) -> bool:
    """Return True when prediction uncertainty exceeds triage thresholds."""
    return confidence < confidence_threshold or top1_top2_margin < margin_threshold


class BaseImageClassifier(ABC):
    """Pluggable image classifier contract for MODEL_REGISTRY adapters."""

    model_key: str
    model_version: str
    supports_gradcam: bool = False

    @abstractmethod
    def load(self) -> None:
        """Load model weights once at Worker startup."""

    @abstractmethod
    def get_labels(self) -> list[str]:
        """Return ordered class labels matching the model's output logits."""

    @abstractmethod
    def predict(
        self,
        image_path: Path,
        heatmap_output_path: Path | None = None,
        top_k: int = 3,
    ) -> PredictResult:
        """Run single-image inference and optionally write an overlay heatmap PNG."""
