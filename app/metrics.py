"""Prometheus metrics, served at /metrics.

Label values must come from small fixed sets, because Prometheus stores one
time series for every combination. Nothing a client can make up is a label.
"""

import time
from typing import Literal

from prometheus_client import Counter, Gauge, Histogram
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.services.detector import Prediction

HTTP_REQUESTS = Counter(
    "cv_http_requests_total", "HTTP requests answered.", ["method", "path", "status"]
)
HTTP_DURATION = Histogram(
    "cv_http_request_duration_seconds",
    "Time from a request's arrival to the end of its response.",
    ["method", "path"],
    buckets=(0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)

FRAMES = Counter("cv_frames_processed_total", "Images run through the model.", ["source"])
OBJECTS = Counter("cv_objects_detected_total", "Objects found.", ["label"])
STAGE_DURATION = Histogram(
    "cv_detection_stage_seconds",
    "Time spent on one image in each stage of detection.",
    ["stage"],
    buckets=(
        *(0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04),
        *(0.05, 0.06, 0.08, 0.1, 0.15, 0.25, 0.5, 1),
    ),
)

ACTIVE_STREAMS = Gauge("cv_active_streams", "Live WebSocket streams open now.")
STREAM_FRAMES_DROPPED = Counter(
    "cv_stream_frames_dropped_total", "Live frames skipped because newer ones had arrived."
)

VIDEOS_WAITING = Gauge("cv_videos_waiting", "Videos queued behind the one being processed.")
VIDEO_JOBS = Counter("cv_video_jobs_total", "Video jobs finished.", ["status"])

MODEL_INFO = Gauge("cv_model_info", "Always 1. The labels describe the model.", ["model", "device"])

# Create the known label values now, so graphs start at zero instead of blank.
for _source in ("image", "video", "stream"):
    FRAMES.labels(_source)
for _status in ("completed", "failed"):
    VIDEO_JOBS.labels(_status)

KNOWN_METHODS = {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}


def record_prediction(source: Literal["image", "video", "stream"], prediction: Prediction) -> None:
    FRAMES.labels(source).inc()
    for detection in prediction.detections:
        OBJECTS.labels(detection.label).inc()
    timings = prediction.timings
    STAGE_DURATION.labels("wait").observe(timings.wait_ms / 1000)
    STAGE_DURATION.labels("preprocess").observe(timings.preprocess_ms / 1000)
    STAGE_DURATION.labels("inference").observe(timings.inference_ms / 1000)
    STAGE_DURATION.labels("postprocess").observe(timings.postprocess_ms / 1000)


class HttpMetricsMiddleware:
    """Counts and times HTTP requests, apart from Prometheus's own."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] == "/metrics":
            await self.app(scope, receive, send)
            return

        # Stays 500 if the app raises before it starts a response.
        status = 500

        async def send_and_note_status(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        started = time.perf_counter()
        try:
            await self.app(scope, receive, send_and_note_status)
        finally:
            method = scope["method"] if scope["method"] in KNOWN_METHODS else "other"
            # The route's template, such as /jobs/{job_id}, filled in by the router.
            path = getattr(scope.get("route"), "path", "unmatched")
            HTTP_REQUESTS.labels(method, path, status).inc()
            HTTP_DURATION.labels(method, path).observe(time.perf_counter() - started)
