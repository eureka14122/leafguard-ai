"""Unified application settings loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

API_V1_PREFIX = "/api/v1"
DEFAULT_TEST_USERS: tuple[str, ...] = ("user_alice", "user_bob", "user_charlie")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "dev"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"

    data_dir: Path = Path("./data")
    default_model_key: str = "plant_resnet50"
    local_model_dir: str = ""
    hf_endpoint: str = ""

    max_upload_mb: int = Field(default=10, ge=1, le=100)
    max_image_pixels: int = Field(default=16_000_000, ge=65_536)
    worker_poll_interval_sec: float = Field(default=0.5, gt=0.0)
    task_timeout_sec: int = Field(default=60, ge=5)
    request_timeout_sec: int = Field(default=10, ge=1)

    review_confidence_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    review_margin_threshold: float = Field(default=0.15, ge=0.0, le=1.0)

    use_mock_model: bool = False

    @field_validator("api_base_url")
    @classmethod
    def _normalize_api_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if cleaned.endswith(API_V1_PREFIX):
            raise ValueError("API_BASE_URL must be origin-only (do not include /api/v1)")
        return cleaned

    @field_validator("data_dir", mode="after")
    @classmethod
    def _resolve_data_dir(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def heatmap_dir(self) -> Path:
        return self.data_dir / "heatmaps"

    @property
    def worker_lock_path(self) -> Path:
        return self.data_dir / "worker.lock"

    @property
    def api_v1_url(self) -> str:
        return f"{self.api_base_url}{API_V1_PREFIX}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance (call `get_settings.cache_clear()` in tests)."""
    return Settings()
