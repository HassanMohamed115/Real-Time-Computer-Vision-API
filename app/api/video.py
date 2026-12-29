import shutil
from pathlib import Path
from typing import Annotated, BinaryIO

from fastapi import APIRouter, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import FileResponse

from app.api.dependencies import JobsDep, SettingsDep
from app.schemas import JobResponse, VideoResult
from app.services.jobs import Job, JobStatus, QueueFullError
from app.services.video_processor import InvalidVideoError, VideoTooLargeError, probe_video

router = APIRouter(tags=["video"])

COPY_CHUNK_BYTES = 1024 * 1024


def _save_upload(source: BinaryIO, destination: Path, max_mb: int) -> None:
    remaining = max_mb * 1024 * 1024
    with destination.open("wb") as file:
        while chunk := source.read(COPY_CHUNK_BYTES):
            remaining -= len(chunk)
            if remaining < 0:
                raise VideoTooLargeError(f"File is larger than {max_mb} MB.")
            file.write(chunk)


def _to_response(job: Job, request: Request) -> JobResponse:
    total = job.info.frame_count
    if job.status is JobStatus.COMPLETED:
        progress = 1.0
    elif total is None:
        progress = None
    else:
        # The stated frame count can be slightly off, and only a finished job is 100%.
        progress = min(job.frames_done / total, 0.99)

    result = None
    if job.summary is not None:
        summary = job.summary
        result = VideoResult(
            url=str(request.url_for("get_job_result", job_id=job.id)),
            frames=summary.frames,
            processing_seconds=round(summary.processing_seconds, 2),
            processing_fps=round(summary.frames / summary.processing_seconds, 1),
            max_objects_per_frame=summary.max_objects_per_frame,
        )
    return JobResponse(
        job_id=job.id,
        status=job.status,
        progress=None if progress is None else round(progress, 3),
        frames_done=job.frames_done,
        frames_total=total,
        error=job.error,
        result=result,
    )


def _get_job(job_id: str, jobs: JobsDep) -> Job:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such job, or it has expired.")
    return job


@router.post(
    "/detect/video",
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        413: {"description": "The file, its frames or its length are over the limit."},
        415: {"description": "The file is not a supported video."},
        503: {"description": "Too many videos are already waiting."},
    },
)
def detect_video(
    file: UploadFile,
    request: Request,
    response: Response,
    jobs: JobsDep,
    settings: SettingsDep,
    confidence: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    iou: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
) -> JobResponse:
    """Queue a video for detection and return straight away.

    Follow the job at `GET /jobs/{job_id}`, then download the annotated video
    from `GET /jobs/{job_id}/result`.
    """
    directory = jobs.create_directory()
    try:
        source = directory / "source"
        _save_upload(file.file, source, settings.max_video_mb)
        job = jobs.submit(
            directory,
            probe_video(source, jobs.limits),
            confidence=settings.confidence if confidence is None else confidence,
            iou=settings.iou if iou is None else iou,
        )
    except Exception as error:
        shutil.rmtree(directory, ignore_errors=True)
        if isinstance(error, VideoTooLargeError):
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, str(error)) from error
        if isinstance(error, InvalidVideoError):
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(error)) from error
        if isinstance(error, QueueFullError):
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(error)) from error
        raise

    response.headers["Location"] = str(request.url_for("get_job", job_id=job.id))
    return _to_response(job, request)


@router.get("/jobs/{job_id}", responses={404: {"description": "Unknown or expired job."}})
def get_job(job_id: str, request: Request, jobs: JobsDep) -> JobResponse:
    """Report a video job's status and progress."""
    return _to_response(_get_job(job_id, jobs), request)


@router.get(
    "/jobs/{job_id}/result",
    response_class=FileResponse,
    responses={
        200: {"content": {"video/mp4": {}}, "description": "The annotated video."},
        404: {"description": "Unknown or expired job."},
        409: {"description": "The job has not finished, or it failed."},
    },
)
def get_job_result(job_id: str, jobs: JobsDep) -> FileResponse:
    """Download the annotated video."""
    job = _get_job(job_id, jobs)
    if job.status is not JobStatus.COMPLETED:
        raise HTTPException(status.HTTP_409_CONFLICT, f"The job is {job.status}.")
    return FileResponse(job.result_path, media_type="video/mp4", filename=f"{job.id}.mp4")
