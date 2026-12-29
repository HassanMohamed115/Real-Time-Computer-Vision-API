"""Live stream tests with a fake detector."""

import asyncio
import io
import time

import pytest
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from app.api.dependencies import get_stream_slots
from app.main import app


def jpeg(size=(100, 50)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "red").save(buffer, "JPEG")
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def slots(client):
    """Allow a single stream. `client` removes the override afterwards."""
    semaphore = asyncio.Semaphore(1)
    app.dependency_overrides[get_stream_slots] = lambda: semaphore
    return semaphore


def test_answers_each_frame(client):
    with client.websocket_connect("/ws/stream") as socket:
        for number in (1, 2, 3):
            socket.send_bytes(jpeg())
            reply = socket.receive_json()
            assert reply["type"] == "detections"
            assert (reply["frame"], reply["dropped"]) == (number, 0)
            assert (reply["image_width"], reply["image_height"]) == (100, 50)
            assert reply["detections"][0]["label"] == "person"
            assert reply["timings"]["inference_ms"] == 2


def test_skips_to_the_newest_frame_when_behind(client, detector):
    with client.websocket_connect("/ws/stream") as socket:
        detector.may_run.clear()
        socket.send_bytes(jpeg(size=(101, 50)))
        assert detector.entered.wait(timeout=10)
        for width in (102, 103, 104, 105):
            socket.send_bytes(jpeg(size=(width, 50)))
        time.sleep(0.5)  # Let the server receive them all while the model is busy.
        detector.may_run.set()

        first, second = socket.receive_json(), socket.receive_json()
        assert (first["frame"], first["image_width"], first["dropped"]) == (1, 101, 0)
        assert (second["frame"], second["image_width"], second["dropped"]) == (5, 105, 3)


def test_bad_frames_do_not_end_the_stream(client, detector, settings):
    with client.websocket_connect("/ws/stream") as socket:
        socket.send_bytes(b"not an image")
        reply = socket.receive_json()
        assert (reply["type"], reply["frame"]) == ("error", 1)
        assert "not a readable image" in reply["detail"]

        socket.send_text("hello")
        assert "binary message" in socket.receive_json()["detail"]

        socket.send_bytes(b"0" * (settings.max_upload_bytes + 1))
        assert "larger than 1 MB" in socket.receive_json()["detail"]
        assert detector.calls == []

        socket.send_bytes(jpeg())
        assert socket.receive_json()["type"] == "detections"


def test_thresholds_reach_the_detector(client, detector):
    with client.websocket_connect("/ws/stream?confidence=0&iou=0.5") as socket:
        socket.send_bytes(jpeg())
        socket.receive_json()
    assert (detector.calls[0]["confidence"], detector.calls[0]["iou"]) == (0, 0.5)


def test_rejects_threshold_out_of_range(client):
    with pytest.raises(WebSocketDisconnect) as error:
        with client.websocket_connect("/ws/stream?confidence=2"):
            pass
    assert error.value.code == 1008


def test_limits_streams_and_frees_the_slot_afterwards(client, slots):
    with client.websocket_connect("/ws/stream") as first:
        first.send_bytes(jpeg())
        first.receive_json()
        with client.websocket_connect("/ws/stream") as second:
            with pytest.raises(WebSocketDisconnect) as error:
                second.receive_json()
        assert error.value.code == 1013
    assert not slots.locked()


def test_slot_is_freed_when_client_leaves_mid_detection(client, detector, slots):
    with client.websocket_connect("/ws/stream") as socket:
        detector.may_run.clear()
        socket.send_bytes(jpeg())
        assert detector.entered.wait(timeout=10)
        socket.close()
        detector.may_run.set()
    assert not slots.locked()


def test_demo_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "/ws/stream" in response.text
