from typing import Annotated

from fastapi import Depends, Request

from app.config import Settings, get_settings
from app.services.detector import Detector


def get_detector(request: Request) -> Detector:
    """The detector loaded once at startup (see app.main)."""
    return request.app.state.detector


DetectorDep = Annotated[Detector, Depends(get_detector)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
