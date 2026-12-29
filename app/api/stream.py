"""Live detection over a WebSocket.

The client sends each video frame as one binary message holding an encoded
image. The server answers with JSON: a `StreamResult`, or a `StreamError` for a
frame it can't read. When frames arrive faster than the model can handle them,
only the newest one is kept, so the delay doesn't grow.
"""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect, status
from fastapi.concurrency import run_in_threadpool

from app import metrics
from app.api.dependencies import DetectorDep, SettingsDep, StreamSlotsDep
from app.config import Settings
from app.schemas import StreamError, StreamResult
from app.services.detector import Detector
from app.services.images import ImageTooLargeError, InvalidImageError, decode_image

router = APIRouter()

# A frame's position in the stream, counting from 1, and its bytes.
# The bytes are None when the client sent a text message.
Frame = tuple[int, bytes | None]


async def _receive_frames(websocket: WebSocket, latest: asyncio.Queue[Frame]) -> None:
    """Keep only the newest frame in `latest`, until the client disconnects."""
    number = 0
    while (message := await websocket.receive())["type"] != "websocket.disconnect":
        number += 1
        if latest.full():
            latest.get_nowait()
            metrics.STREAM_FRAMES_DROPPED.inc()
        latest.put_nowait((number, message.get("bytes")))


def _detect(
    data: bytes | None, detector: Detector, settings: Settings, confidence: float, iou: float
) -> dict:
    if data is None:
        raise InvalidImageError("Send each frame as a binary message.")
    if len(data) > settings.max_upload_bytes:
        raise ImageTooLargeError(f"Frame is larger than {settings.max_upload_mb} MB.")
    image = decode_image(data, settings.max_image_megapixels)
    prediction = detector.predict(image, confidence, iou)
    metrics.record_prediction("stream", prediction)
    height, width = image.shape[:2]
    return {
        "image_width": width,
        "image_height": height,
        "detections": prediction.detections,
        "timings": prediction.timings,
    }


async def _send_results(
    websocket: WebSocket,
    latest: asyncio.Queue[Frame],
    detector: Detector,
    settings: Settings,
    confidence: float,
    iou: float,
) -> None:
    handled = 0
    while True:
        number, data = await latest.get()
        handled += 1
        try:
            fields = await run_in_threadpool(_detect, data, detector, settings, confidence, iou)
            reply = StreamResult(frame=number, dropped=number - handled, **fields)
        except (InvalidImageError, ImageTooLargeError) as error:
            reply = StreamError(frame=number, detail=str(error))
        await websocket.send_text(reply.model_dump_json())


@router.websocket("/ws/stream")
async def stream(
    websocket: WebSocket,
    detector: DetectorDep,
    settings: SettingsDep,
    slots: StreamSlotsDep,
    confidence: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    iou: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
) -> None:
    await websocket.accept()
    if slots.locked():
        # Closed after accepting, because browsers hide the reason otherwise.
        await websocket.close(status.WS_1013_TRY_AGAIN_LATER, "Too many live streams.")
        return

    async with slots:
        metrics.ACTIVE_STREAMS.inc()
        latest: asyncio.Queue[Frame] = asyncio.Queue(maxsize=1)
        tasks = [
            asyncio.create_task(_receive_frames(websocket, latest)),
            asyncio.create_task(
                _send_results(
                    websocket,
                    latest,
                    detector,
                    settings,
                    confidence=settings.confidence if confidence is None else confidence,
                    iou=settings.iou if iou is None else iou,
                )
            ),
        ]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            metrics.ACTIVE_STREAMS.dec()

    for task in done:
        error = task.exception()
        # Sending to a client that has just left is a normal way for a stream to end.
        if error is not None and not isinstance(error, WebSocketDisconnect):
            raise error
