"""Response models shared by the API endpoints."""

from typing import Literal

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Box corners in pixels of the original image."""

    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    class_id: int
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: BoundingBox


class Timings(BaseModel):
    """Milliseconds spent in each stage of a prediction."""

    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float


class DetectionResponse(BaseModel):
    image_width: int
    image_height: int
    count: int
    detections: list[Detection]
    timings: Timings


class VideoResult(BaseModel):
    url: str
    frames: int
    processing_seconds: float
    processing_fps: float
    max_objects_per_frame: dict[str, int] = Field(
        description="For each label, the most objects seen together in one frame."
    )


class JobResponse(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    progress: float | None = Field(
        description="From 0 to 1, or null when the file doesn't state its length."
    )
    frames_done: int
    frames_total: int | None
    error: str | None = None
    result: VideoResult | None = None


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
