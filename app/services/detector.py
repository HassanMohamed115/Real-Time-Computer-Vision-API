"""YOLO object detector."""

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from app.schemas import BoundingBox, Detection, Timings


@dataclass(frozen=True)
class Prediction:
    detections: list[Detection]
    timings: Timings


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


class Detector:
    """Wraps one YOLO model.

    An Ultralytics model keeps per-call state, so it is not thread-safe. The API
    calls `predict` from a thread pool, and the lock keeps those calls in turn.
    """

    def __init__(self, model_path: str, device: str = "auto", image_size: int = 640) -> None:
        # Ultralytics downloads known weights to this path when they are missing.
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        self.model_name = Path(model_path).name
        self.device = resolve_device(device)
        self.image_size = image_size
        self._model = YOLO(model_path)
        self._lock = threading.Lock()

    def warm_up(self) -> None:
        """Run one blank image, so the first real request isn't the slow one."""
        blank = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        self.predict(blank, confidence=0.25, iou=0.7)

    def predict(self, image: np.ndarray, confidence: float, iou: float) -> Prediction:
        """Detect objects in a BGR image of shape (height, width, 3)."""
        started = time.perf_counter()
        with self._lock:
            waited = time.perf_counter() - started
            # Full precision on purpose: GTX 16-series GPUs give bad FP16 results.
            result = self._model.predict(
                image,
                conf=confidence,
                iou=iou,
                imgsz=self.image_size,
                device=self.device,
                quantize=32,
                verbose=False,
            )[0]

        detections = [
            Detection(
                class_id=int(class_id),
                label=result.names[int(class_id)],
                confidence=round(float(score), 4),
                box=BoundingBox(x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1)),
            )
            for (x1, y1, x2, y2), score, class_id in zip(
                result.boxes.xyxy.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.cls.tolist(),
                strict=True,
            )
        ]
        speed = result.speed
        return Prediction(
            detections=detections,
            timings=Timings(
                wait_ms=round(waited * 1000, 2),
                preprocess_ms=round(speed["preprocess"], 2),
                inference_ms=round(speed["inference"], 2),
                postprocess_ms=round(speed["postprocess"], 2),
            ),
        )
