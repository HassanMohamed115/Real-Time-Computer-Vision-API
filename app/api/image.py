from enum import StrEnum
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response, UploadFile, status

from app import metrics
from app.api.dependencies import DetectorDep, SettingsDep
from app.schemas import DetectionResponse
from app.services.images import (
    ImageTooLargeError,
    InvalidImageError,
    decode_image,
    draw_detections,
    encode_jpeg,
)

router = APIRouter(prefix="/detect", tags=["detection"])


class OutputFormat(StrEnum):
    JSON = "json"
    IMAGE = "image"


# A plain `def`, so FastAPI runs it in a worker thread and inference
# doesn't block the event loop.
@router.post(
    "/image",
    response_model=DetectionResponse,
    responses={
        200: {"content": {"image/jpeg": {}}, "description": "Detections, or an annotated JPEG."},
        413: {"description": "The file or the image dimensions are too large."},
        415: {"description": "The file is not a supported image."},
    },
)
def detect_image(
    file: UploadFile,
    detector: DetectorDep,
    settings: SettingsDep,
    confidence: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    iou: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    output: OutputFormat = OutputFormat.JSON,
):
    """Detect objects in one image.

    `confidence` and `iou` default to the server settings. Use `output=image`
    to get the picture back with boxes drawn on it.
    """
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"File is larger than {settings.max_upload_mb} MB.",
        )

    try:
        image = decode_image(data, settings.max_image_megapixels)
    except ImageTooLargeError as error:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, str(error)) from error
    except InvalidImageError as error:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(error)) from error

    prediction = detector.predict(
        image,
        confidence=settings.confidence if confidence is None else confidence,
        iou=settings.iou if iou is None else iou,
    )

    metrics.record_prediction("image", prediction)

    if output is OutputFormat.IMAGE:
        annotated = draw_detections(image, prediction.detections)
        return Response(encode_jpeg(annotated), media_type="image/jpeg")

    height, width = image.shape[:2]
    return DetectionResponse(
        image_width=width,
        image_height=height,
        count=len(prediction.detections),
        detections=prediction.detections,
        timings=prediction.timings,
    )
