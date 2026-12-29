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

    wait_ms: float = Field(description="Waiting for the model to finish other images.")
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float


class DetectionResponse(BaseModel):
    image_width: int
    image_height: int
    count: int
    detections: list[Detection]
    timings: Timings


class StreamResult(BaseModel):
    """What was found in one frame of a live stream."""

    type: Literal["detections"] = "detections"
    frame: int = Field(description="The frame's position in the stream, counting from 1.")
    dropped: int = Field(description="Frames skipped so far because newer ones had arrived.")
    image_width: int
    image_height: int
    detections: list[Detection]
    timings: Timings


class StreamError(BaseModel):
    """A frame that could not be read. The stream stays open."""

    type: Literal["error"] = "error"
    frame: int
    detail: str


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
