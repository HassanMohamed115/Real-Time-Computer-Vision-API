from typing import Annotated

from fastapi import Depends, Request

from app.config import Settings, get_settings
from app.services.detector import Detector
from app.services.jobs import JobManager


def get_detector(request: Request) -> Detector:
    """The detector loaded once at startup (see app.main)."""
    return request.app.state.detector


def get_jobs(request: Request) -> JobManager:
    return request.app.state.jobs


DetectorDep = Annotated[Detector, Depends(get_detector)]
JobsDep = Annotated[JobManager, Depends(get_jobs)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
