"""Response models shared by the API endpoints."""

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


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
