"""Decoding uploaded images and drawing detections on them."""

import io

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.schemas import Detection

ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP", "BMP")


class InvalidImageError(ValueError):
    """The upload is not an image this API can read."""


class ImageTooLargeError(ValueError):
    """The image has more pixels than the configured limit."""


def decode_image(data: bytes, max_megapixels: int) -> np.ndarray:
    """Decode image bytes to a BGR array, with any EXIF rotation applied.

    The format comes from the bytes themselves; a file name or content type
    sent by the client can be wrong.
    """
    try:
        # Opening reads only the header, so the size check runs before decoding.
        with Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS) as image:
            if image.width * image.height > max_megapixels * 1_000_000:
                raise ImageTooLargeError(
                    f"Image is {image.width}x{image.height}; "
                    f"the limit is {max_megapixels} megapixels."
                )
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except ImageTooLargeError:
        raise
    except Image.DecompressionBombError as error:
        raise ImageTooLargeError("Image has too many pixels.") from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise InvalidImageError(
            f"File is not a readable image. Supported formats: {', '.join(ALLOWED_FORMATS)}."
        ) from error
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _class_color(class_id: int) -> tuple[int, int, int]:
    """A fixed, bright BGR colour for each class."""
    hue = (class_id * 47) % 180
    blue, green, red = cv2.cvtColor(np.uint8([[[hue, 200, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(blue), int(green), int(red)


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Return a copy of the image with labelled boxes."""
    annotated = image.copy()
    scale = max(0.4, min(image.shape[:2]) / 1200)
    thickness = max(1, round(scale * 2))
    line_width = max(2, round(scale * 4))

    for detection in detections:
        color = _class_color(detection.class_id)
        box = detection.box
        x1, y1, x2, y2 = (round(value) for value in (box.x1, box.y1, box.x2, box.y2))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_width)

        text = f"{detection.label} {detection.confidence:.2f}"
        (width, height), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )
        # Put the label above the box, or inside it when the box touches the top.
        top = max(0, y1 - height - baseline)
        cv2.rectangle(annotated, (x1, top), (x1 + width, top + height + baseline), color, -1)
        cv2.putText(
            annotated,
            text,
            (x1, top + height),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )
    return annotated


def encode_jpeg(image: np.ndarray, quality: int = 90) -> bytes:
    success, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        raise RuntimeError("Could not encode the image as JPEG.")
    return buffer.tobytes()
