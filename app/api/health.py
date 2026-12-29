from fastapi import APIRouter

from app.api.dependencies import DetectorDep
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health")
def health(detector: DetectorDep) -> HealthResponse:
    """Report that the model is loaded, and the device it runs on."""
    return HealthResponse(status="ok", model=detector.model_name, device=detector.device)
