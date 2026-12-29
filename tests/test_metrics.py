"""Metrics tests. Counters are global, so each test compares before and after."""

import io
import threading

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from prometheus_client import REGISTRY

from app.main import app


class Change:
    """The change in a metric since this object was made."""

    def __init__(self, name: str, **labels: str) -> None:
        self.name, self.labels = name, labels
        self.before = self.value()

    def value(self) -> float:
        return REGISTRY.get_sample_value(self.name, self.labels) or 0

    def __call__(self) -> float:
        return self.value() - self.before


def image() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (100, 50)).save(buffer, "PNG")
    return buffer.getvalue()


def http_change(method: str, path: str, status: int) -> Change:
    return Change("cv_http_requests_total", method=method, path=path, status=str(status))


def test_image_request_is_measured(client):
    frames = Change("cv_frames_processed_total", source="image")
    objects = Change("cv_objects_detected_total", label="person")
    inference = Change("cv_detection_stage_seconds_sum", stage="inference")
    wait = Change("cv_detection_stage_seconds_sum", stage="wait")
    requests = http_change("POST", "/detect/image", 200)
    timed = Change("cv_http_request_duration_seconds_count", method="POST", path="/detect/image")

    client.post("/detect/image", files={"file": image()})

    assert (frames(), objects(), requests(), timed()) == (1, 1, 1, 1)
    assert inference() == pytest.approx(0.002)
    assert wait() == pytest.approx(0.0005)


def test_failed_requests_are_counted_by_status(client, detector):
    rejected = http_change("POST", "/detect/image", 415)
    client.post("/detect/image", files={"file": b"not an image"})
    assert rejected() == 1

    def broken_predict(*args, **kwargs):
        raise RuntimeError

    detector.predict = broken_predict
    crashed = http_change("POST", "/detect/image", 500)
    TestClient(app, raise_server_exceptions=False).post("/detect/image", files={"file": image()})
    assert crashed() == 1


def test_clients_cannot_create_new_label_values(client):
    jobs = http_change("GET", "/jobs/{job_id}", 404)
    client.get("/jobs/one")
    client.get("/jobs/two")
    assert jobs() == 2

    unmatched = http_change("other", "unmatched", 404)
    client.request("MADEUP", "/no/such/page")
    assert unmatched() == 1


def test_stream_is_measured(client, detector):
    frames = Change("cv_frames_processed_total", source="stream")
    dropped = Change("cv_stream_frames_dropped_total")
    active = Change("cv_active_streams")

    with client.websocket_connect("/ws/stream") as socket:
        detector.may_run.clear()
        socket.send_bytes(image())
        assert detector.entered.wait(timeout=10)
        assert active() == 1
        for _ in range(3):
            socket.send_bytes(image())
        while dropped() < 2:
            threading.Event().wait(0.01)
        detector.may_run.set()
        socket.receive_json()
        socket.receive_json()
    assert (frames(), dropped(), active()) == (2, 2, 0)


def test_metrics_page(client):
    own_requests = http_change("GET", "/metrics", 200)
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert 'cv_video_jobs_total{status="failed"}' in response.text
    assert own_requests() == 0
