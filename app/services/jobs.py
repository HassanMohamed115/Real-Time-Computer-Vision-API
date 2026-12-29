"""Background video jobs.

Jobs live in memory and run one at a time, which suits a single server with a
single GPU. They don't survive a restart.
"""

import logging
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

import numpy as np

from app import metrics
from app.schemas import Detection
from app.services.detector import Detector
from app.services.video_processor import (
    InvalidVideoError,
    ProcessingStoppedError,
    VideoInfo,
    VideoLimits,
    VideoSummary,
    VideoTooLargeError,
    process_video,
)

logger = logging.getLogger("uvicorn.error")


class JobStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class QueueFullError(RuntimeError):
    """Too many jobs are already waiting."""


@dataclass(frozen=True)
class Job:
    """A snapshot of a job. Updates replace it, so readers never see half of one."""

    id: str
    directory: Path
    info: VideoInfo
    confidence: float
    iou: float
    status: JobStatus = JobStatus.QUEUED
    frames_done: int = 0
    summary: VideoSummary | None = None
    error: str | None = None
    finished_at: float | None = None

    @property
    def source_path(self) -> Path:
        return self.directory / "source"

    @property
    def result_path(self) -> Path:
        return self.directory / "result.mp4"


class JobManager:
    def __init__(
        self,
        detector: Detector,
        work_dir: Path,
        limits: VideoLimits,
        max_pending: int,
        ttl_seconds: float,
    ) -> None:
        self.limits = limits
        self._detector = detector
        self._work_dir = work_dir
        self._max_pending = max_pending
        self._ttl_seconds = ttl_seconds
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video")

    def create_directory(self) -> Path:
        """Make a new job's folder. The upload goes into it as `source`."""
        directory = self._work_dir / uuid.uuid4().hex
        directory.mkdir(parents=True)
        return directory

    def submit(self, directory: Path, info: VideoInfo, confidence: float, iou: float) -> Job:
        """Queue the video saved in `directory`."""
        self._remove_expired()
        job = Job(directory.name, directory, info, confidence, iou)
        with self._lock:
            pending = sum(job.status is JobStatus.QUEUED for job in self._jobs.values())
            if pending >= self._max_pending:
                raise QueueFullError("Too many videos are waiting. Try again later.")
            self._jobs[job.id] = job
        metrics.VIDEOS_WAITING.inc()
        self._executor.submit(self._run, job)
        return job

    def get(self, job_id: str) -> Job | None:
        self._remove_expired()
        with self._lock:
            return self._jobs.get(job_id)

    def shutdown(self) -> None:
        """Stop the running job at its next frame, and drop the queued ones."""
        self._stopping.set()
        self._executor.shutdown(wait=True, cancel_futures=True)

    def _update(self, job_id: str, **changes) -> None:
        with self._lock:
            self._jobs[job_id] = replace(self._jobs[job_id], **changes)

    def _detect(self, frame: np.ndarray, job: Job) -> list[Detection]:
        prediction = self._detector.predict(frame, job.confidence, job.iou)
        metrics.record_prediction("video", prediction)
        return prediction.detections

    def _run(self, job: Job) -> None:
        metrics.VIDEOS_WAITING.dec()
        self._update(job.id, status=JobStatus.PROCESSING)
        try:
            summary = process_video(
                job.source_path,
                job.result_path,
                job.info,
                self.limits,
                detect=lambda frame: self._detect(frame, job),
                on_frame=lambda frames: self._update(job.id, frames_done=frames),
                should_stop=self._stopping.is_set,
            )
        except (InvalidVideoError, VideoTooLargeError, ProcessingStoppedError) as error:
            self._fail(job, str(error))
        except Exception:
            logger.exception("Video job %s failed", job.id)
            self._fail(job, "The video could not be processed.")
        else:
            job.source_path.unlink(missing_ok=True)
            self._update(
                job.id,
                status=JobStatus.COMPLETED,
                summary=summary,
                finished_at=time.monotonic(),
            )
            metrics.VIDEO_JOBS.labels("completed").inc()

    def _fail(self, job: Job, message: str) -> None:
        shutil.rmtree(job.directory, ignore_errors=True)
        self._update(job.id, status=JobStatus.FAILED, error=message, finished_at=time.monotonic())
        metrics.VIDEO_JOBS.labels("failed").inc()

    def _remove_expired(self) -> None:
        cutoff = time.monotonic() - self._ttl_seconds
        with self._lock:
            expired = [
                job
                for job in self._jobs.values()
                if job.finished_at is not None and job.finished_at < cutoff
            ]
            for job in expired:
                del self._jobs[job.id]
        for job in expired:
            shutil.rmtree(job.directory, ignore_errors=True)
