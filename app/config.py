"""Application settings, overridable with CV_* environment variables or a .env file."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CV_", env_file=".env", extra="ignore")

    model_path: str = "models/yolo11n.pt"
    # "auto" picks the GPU when one is available, otherwise the CPU.
    device: str = "auto"
    image_size: int = Field(default=640, ge=32, le=1920, multiple_of=32)
    confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    iou: float = Field(default=0.7, ge=0.0, le=1.0)
    max_upload_mb: int = Field(default=10, ge=1)
    # Guards against small files that decompress into enormous images.
    # Applies to video frames too.
    max_image_megapixels: int = Field(default=40, ge=1)

    max_video_mb: int = Field(default=200, ge=1)
    max_video_seconds: int = Field(default=600, ge=1)
    # Videos waiting behind the one being processed.
    max_pending_videos: int = Field(default=5, ge=1)
    # How long a finished job and its video stay available.
    job_ttl_minutes: int = Field(default=60, ge=1)

    # Live WebSocket streams open at the same time.
    max_streams: int = Field(default=4, ge=1)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
