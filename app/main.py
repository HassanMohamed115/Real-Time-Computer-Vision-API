import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import health, image
from app.config import get_settings
from app.services.detector import Detector

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model before the server accepts requests."""
    settings = get_settings()
    detector = Detector(settings.model_path, settings.device, settings.image_size)
    detector.warm_up()
    app.state.detector = detector
    logger.info("Loaded %s on %s", detector.model_name, detector.device)
    yield


app = FastAPI(
    title="Real-Time Computer Vision API",
    description="YOLO object detection over HTTP.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(health.router)
app.include_router(image.router)
