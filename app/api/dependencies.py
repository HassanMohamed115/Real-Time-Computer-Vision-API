import asyncio
from typing import Annotated

from fastapi import Depends
from fastapi.requests import HTTPConnection

from app.config import Settings, get_settings
from app.services.detector import Detector
from app.services.jobs import JobManager


# HTTPConnection covers both HTTP requests and WebSockets.
def get_detector(connection: HTTPConnection) -> Detector:
    """The detector loaded once at startup (see app.main)."""
    return connection.app.state.detector


def get_jobs(connection: HTTPConnection) -> JobManager:
    return connection.app.state.jobs


def get_stream_slots(connection: HTTPConnection) -> asyncio.Semaphore:
    """One slot for each live stream allowed at the same time."""
    return connection.app.state.stream_slots


DetectorDep = Annotated[Detector, Depends(get_detector)]
JobsDep = Annotated[JobManager, Depends(get_jobs)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
StreamSlotsDep = Annotated[asyncio.Semaphore, Depends(get_stream_slots)]
