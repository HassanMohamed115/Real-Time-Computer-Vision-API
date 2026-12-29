import asyncio
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_detector, get_jobs, get_stream_slots
from app.config import Settings, get_settings
from app.main import app
from app.schemas import BoundingBox, Detection, Timings
from app.services.detector import Prediction
from app.services.jobs import JobManager
from app.services.video_processor import VideoLimits


class FakeDetector:
    """Finds one person in every image.

    Clear `may_run` to hold it mid-prediction; `entered` tells when it got there.
    """

    model_name = "fake.pt"
    device = "cpu"

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.entered = threading.Event()
        self.may_run = threading.Event()
        self.may_run.set()

    def predict(self, image: np.ndarray, confidence: float, iou: float) -> Prediction:
        self.entered.set()
        assert self.may_run.wait(timeout=30)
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
            timings=Timings(wait_ms=0.5, preprocess_ms=1, inference_ms=2, postprocess_ms=3),
        )


@pytest.fixture
def detector() -> FakeDetector:
    return FakeDetector()


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, max_upload_mb=1, max_image_megapixels=1, max_video_mb=1)


@pytest.fixture
def jobs(detector: FakeDetector, tmp_path):
    manager = JobManager(
        detector,
        tmp_path / "jobs",
        VideoLimits(max_seconds=3, max_megapixels=1),
        max_pending=1,
        ttl_seconds=3600,
    )
    yield manager
    detector.may_run.set()
    manager.shutdown()


@pytest.fixture
def slots() -> asyncio.Semaphore:
    """Allows a single live stream."""
    return asyncio.Semaphore(1)


@pytest.fixture
def client(detector: FakeDetector, settings: Settings, jobs: JobManager, slots: asyncio.Semaphore):
    app.dependency_overrides[get_detector] = lambda: detector
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_jobs] = lambda: jobs
    app.dependency_overrides[get_stream_slots] = lambda: slots
    # Not used as a context manager, so startup doesn't load the real model.
    yield TestClient(app)
    app.dependency_overrides.clear()
