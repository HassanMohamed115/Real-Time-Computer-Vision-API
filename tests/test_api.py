"""API tests with a fake detector, so they need no model or GPU."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api.dependencies import get_detector
from app.config import Settings, get_settings
from app.main import app
from app.schemas import BoundingBox, Detection, Timings
from app.services.detector import Prediction


class FakeDetector:
    model_name = "fake.pt"
    device = "cpu"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def predict(self, image: np.ndarray, confidence: float, iou: float) -> Prediction:
        self.calls.append({"image": image, "confidence": confidence, "iou": iou})
        return Prediction(
            detections=[
                Detection(
                    class_id=0,
                    label="person",
                    confidence=0.9,
                    box=BoundingBox(x1=10, y1=10, x2=60, y2=40),
                )
            ],
            timings=Timings(preprocess_ms=1, inference_ms=2, postprocess_ms=3),
        )


@pytest.fixture
def detector() -> FakeDetector:
    return FakeDetector()


@pytest.fixture
def client(detector: FakeDetector):
    settings = Settings(_env_file=None, max_upload_mb=1, max_image_megapixels=1)
    app.dependency_overrides[get_detector] = lambda: detector
    app.dependency_overrides[get_settings] = lambda: settings
    # Not used as a context manager, so startup doesn't load the real model.
    yield TestClient(app)
    app.dependency_overrides.clear()


def image_bytes(size=(100, 50), color=(255, 0, 0), format="PNG", **save_options) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format, **save_options)
    return buffer.getvalue()


def upload(client: TestClient, data: bytes, **params):
    return client.post("/detect/image", files={"file": ("photo", data)}, params=params)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "fake.pt", "device": "cpu"}


@pytest.mark.parametrize("format", ["PNG", "JPEG", "WEBP", "BMP"])
def test_returns_detections_as_json(client, format):
    response = upload(client, image_bytes(format=format))
    assert response.status_code == 200
    body = response.json()
    assert (body["image_width"], body["image_height"]) == (100, 50)
    assert body["count"] == 1
    assert body["detections"][0]["label"] == "person"
    assert body["detections"][0]["box"] == {"x1": 10, "y1": 10, "x2": 60, "y2": 40}
    assert body["timings"]["inference_ms"] == 2


def test_returns_annotated_image(client):
    response = upload(client, image_bytes(), output="image")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    annotated = Image.open(io.BytesIO(response.content))
    assert annotated.size == (100, 50)
    # The source was one flat colour, so any other colour is the drawn box.
    assert len(annotated.getcolors(maxcolors=5000)) > 1


def test_detector_gets_bgr_pixels(client, detector):
    upload(client, image_bytes(color=(255, 0, 0)))
    assert detector.calls[0]["image"][0, 0].tolist() == [0, 0, 255]


def test_exif_rotation_is_applied(client):
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotated 90 degrees, as phone cameras write it.
    body = upload(client, image_bytes(format="JPEG", exif=exif)).json()
    assert (body["image_width"], body["image_height"]) == (50, 100)


def test_thresholds_default_to_settings_and_accept_zero(client, detector):
    upload(client, image_bytes())
    upload(client, image_bytes(), confidence=0, iou=0)
    assert [(call["confidence"], call["iou"]) for call in detector.calls] == [(0.25, 0.7), (0, 0)]


def test_rejects_threshold_out_of_range(client):
    assert upload(client, image_bytes(), confidence=1.5).status_code == 422


@pytest.mark.parametrize(
    "data",
    [b"", b"not an image", image_bytes(format="GIF"), image_bytes((400, 400))[:200]],
    ids=["empty", "text", "unsupported-format", "truncated"],
)
def test_rejects_unreadable_files(client, detector, data):
    assert upload(client, data).status_code == 415
    assert detector.calls == []


def test_rejects_large_file(client, detector):
    assert upload(client, b"0" * (1024 * 1024 + 1)).status_code == 413
    assert detector.calls == []


def test_rejects_image_with_too_many_pixels(client, detector):
    # A flat 1.2-megapixel PNG is only a few kilobytes.
    assert upload(client, image_bytes((1200, 1000))).status_code == 413
    assert detector.calls == []
