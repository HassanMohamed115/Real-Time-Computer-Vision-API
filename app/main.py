import asyncio
import logging
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import metrics
from app.api import health, image, stream, video
from app.config import get_settings
from app.services.detector import Detector
from app.services.jobs import JobManager
from app.services.video_processor import VideoLimits

logger = logging.getLogger("uvicorn.error")

DEMO_PAGE = Path(__file__).parent.parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model before serving, and stop video jobs on the way out."""
    settings = get_settings()
    detector = Detector(settings.model_path, settings.device, settings.image_size)
    detector.warm_up()
    app.state.detector = detector
    app.state.stream_slots = asyncio.Semaphore(settings.max_streams)
    metrics.MODEL_INFO.labels(detector.model_name, detector.device).set(1)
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
    description="YOLO object detection for images, videos and live streams.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(metrics.HttpMetricsMiddleware)
app.include_router(health.router)
app.include_router(image.router)
app.include_router(video.router)
app.include_router(stream.router)


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", include_in_schema=False)
def demo_page() -> FileResponse:
    return FileResponse(DEMO_PAGE)
