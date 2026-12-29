import logging
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from app.api import health, image, video
from app.config import get_settings
from app.services.detector import Detector
from app.services.jobs import JobManager
from app.services.video_processor import VideoLimits

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model before serving, and stop video jobs on the way out."""
    settings = get_settings()
    detector = Detector(settings.model_path, settings.device, settings.image_size)
    detector.warm_up()
    app.state.detector = detector
    logger.info("Loaded %s on %s", detector.model_name, detector.device)

    # Jobs are lost on shutdown, so their files are deleted with them.
    with tempfile.TemporaryDirectory(prefix="cv-api-", ignore_cleanup_errors=True) as work_dir:
        jobs = JobManager(
            detector,
            Path(work_dir),
            VideoLimits(settings.max_video_seconds, settings.max_image_megapixels),
            max_pending=settings.max_pending_videos,
            ttl_seconds=settings.job_ttl_minutes * 60,
        )
        app.state.jobs = jobs
        yield
        jobs.shutdown()


app = FastAPI(
    title="Real-Time Computer Vision API",
    description="YOLO object detection over HTTP.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(health.router)
app.include_router(image.router)
app.include_router(video.router)
