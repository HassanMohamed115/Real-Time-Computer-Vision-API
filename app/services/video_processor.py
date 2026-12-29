"""Running detection on every frame of a video file."""

import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from app.schemas import Detection
from app.services.images import draw_detections

DEFAULT_FPS = 30.0


class InvalidVideoError(ValueError):
    """The upload is not a video this API can read."""


class VideoTooLargeError(ValueError):
    """The video is longer, or has bigger frames, than the configured limits."""


class ProcessingStoppedError(RuntimeError):
    """Processing was interrupted because the server is shutting down."""


@dataclass(frozen=True)
class VideoLimits:
    max_seconds: int
    max_megapixels: int


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    # None when the file doesn't say, as with browser-recorded WebM.
    frame_count: int | None


@dataclass(frozen=True)
class VideoSummary:
    frames: int
    processing_seconds: float
    # For each label, the most objects seen together in a single frame.
    max_objects_per_frame: dict[str, int]


def _has_video_signature(path: Path) -> bool:
    """Check for MP4/MOV, WebM/MKV or AVI by the first bytes.

    FFmpeg also reads playlist formats, which can point at other files and
    URLs. Uploads must never reach it unless they are a plain video container.
    """
    with path.open("rb") as file:
        header = file.read(12)
    return (
        header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")
        or header[:4] == b"\x1a\x45\xdf\xa3"
        or (header[:4] == b"RIFF" and header[8:12] == b"AVI ")
    )


@contextmanager
def _open_video(path: Path) -> Iterator[cv2.VideoCapture]:
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        yield capture
    finally:
        capture.release()


def probe_video(path: Path, limits: VideoLimits) -> VideoInfo:
    """Check that a video is readable and within the limits."""
    if not _has_video_signature(path):
        raise InvalidVideoError("File is not a supported video. Use MP4, MOV, WebM, MKV or AVI.")

    with _open_video(path) as capture:
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if width * height > limits.max_megapixels * 1_000_000:
            raise VideoTooLargeError(
                f"Video is {width:.0f}x{height:.0f}; "
                f"the limit is {limits.max_megapixels} megapixels per frame."
            )
        if not capture.read()[0]:
            raise InvalidVideoError("Video has no readable frames.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    # Files without a real frame rate report 0 or a timer rate such as 1000.
    if not 1 <= fps <= 240:
        fps = DEFAULT_FPS
    info = VideoInfo(fps=fps, frame_count=frame_count if frame_count > 0 else None)
    if info.frame_count and info.frame_count / fps > limits.max_seconds:
        raise VideoTooLargeError(f"Video is longer than {limits.max_seconds} seconds.")
    return info


@contextmanager
def _h264_writer(
    path: Path, source: Path, width: int, height: int, fps: float
) -> Iterator[Callable[[np.ndarray], None]]:
    """Encode BGR frames to an MP4 that browsers can play, with the source's audio.

    OpenCV's own writer can't produce H.264 reliably, so frames are piped to FFmpeg.
    """
    log_path = path.with_suffix(".log")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        *("-y", "-loglevel", "error"),
        *("-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}"),
        *("-framerate", f"{fps:.6f}", "-i", "pipe:0"),
        *("-protocol_whitelist", "file", "-i", str(source)),
        # The "?" makes audio optional.
        *("-map", "0:v:0", "-map", "1:a:0?"),
        # H.264 in this pixel format needs even dimensions.
        *("-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"),
        *("-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"),
        *("-c:a", "aac", "-movflags", "+faststart", str(path)),
    ]

    # Errors go to a file: an unread pipe could fill up and block FFmpeg.
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log
        )
        try:
            yield lambda frame: process.stdin.write(frame.tobytes())
            process.stdin.close()
            exit_code = process.wait()
        except OSError as error:
            process.kill()
            process.wait()
            raise RuntimeError(f"FFmpeg stopped early: {_tail(log_path)}") from error
        except BaseException:
            process.kill()
            process.wait()
            raise
    if exit_code != 0:
        raise RuntimeError(f"FFmpeg failed: {_tail(log_path)}")


def _tail(path: Path) -> str:
    return path.read_text(errors="replace")[-500:].strip()


def process_video(
    source: Path,
    destination: Path,
    info: VideoInfo,
    limits: VideoLimits,
    detect: Callable[[np.ndarray], list[Detection]],
    on_frame: Callable[[int], None],
    should_stop: Callable[[], bool],
) -> VideoSummary:
    """Write a copy of the video with detections drawn on every frame.

    `on_frame` receives the number of frames finished so far.
    """
    started = time.perf_counter()
    max_frames = limits.max_seconds * info.fps
    max_objects: Counter[str] = Counter()
    frames = 0

    with _open_video(source) as capture:
        success, frame = capture.read()
        if not success:
            raise InvalidVideoError("Video has no readable frames.")
        # Phone videos are rotated while decoding, so the size comes from the frame.
        height, width = frame.shape[:2]

        with _h264_writer(destination, source, width, height, info.fps) as write:
            while success:
                if should_stop():
                    raise ProcessingStoppedError("The server is shutting down.")
                # Checked here too, since not every file states its length.
                if frames >= max_frames + 1:
                    raise VideoTooLargeError(f"Video is longer than {limits.max_seconds} seconds.")

                detections = detect(frame)
                write(draw_detections(frame, detections))
                # `|` keeps the larger count for each label.
                max_objects |= Counter(detection.label for detection in detections)
                frames += 1
                on_frame(frames)
                success, frame = capture.read()

    return VideoSummary(
        frames=frames,
        processing_seconds=time.perf_counter() - started,
        max_objects_per_frame=dict(max_objects),
    )
