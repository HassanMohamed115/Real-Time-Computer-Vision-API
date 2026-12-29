"""Tests with the real YOLO model. Skip them with: pytest -m "not model"."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
from ultralytics.utils import ASSETS

from app.config import get_settings
from app.services.detector import Detector

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def detector() -> Detector:
    settings = get_settings()
    return Detector(settings.model_path, settings.device, settings.image_size)


@pytest.fixture(scope="module")
def bus_photo() -> np.ndarray:
    """A street photo of a bus and several people, bundled with Ultralytics."""
    return cv2.imread(str(ASSETS / "bus.jpg"))


def test_finds_bus_and_people(detector, bus_photo):
    prediction = detector.predict(bus_photo, confidence=0.5, iou=0.7)
    labels = [detection.label for detection in prediction.detections]
    assert labels.count("bus") == 1
    assert labels.count("person") >= 3

    height, width = bus_photo.shape[:2]
    for detection in prediction.detections:
        assert detection.confidence >= 0.5
        assert 0 <= detection.box.x1 < detection.box.x2 <= width
        assert 0 <= detection.box.y1 < detection.box.y2 <= height


def test_blank_image_has_no_detections(detector):
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    assert detector.predict(blank, confidence=0.25, iou=0.7).detections == []


def test_parallel_calls_do_not_mix_results(detector, bus_photo):
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    expected = detector.predict(bus_photo, confidence=0.5, iou=0.7).detections

    with ThreadPoolExecutor(max_workers=4) as pool:
        predictions = list(
            pool.map(lambda image: detector.predict(image, 0.5, 0.7), [bus_photo, blank] * 8)
        )

    for prediction in predictions[::2]:
        assert prediction.detections == expected
    for prediction in predictions[1::2]:
        assert prediction.detections == []
