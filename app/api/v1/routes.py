
from fastapi import APIRouter

from api.v1.schemas.info import Info, Ok
from api.v1.schemas.requests import RequestArgs
from api.v1.schemas.results import Result
from services.inference import InferenceService
from utils.types import Ready
from utils.types import EmbeddingLayer


inference_service = InferenceService()
router = APIRouter()


@router.get("/health")
async def health() -> Ok:
    return inference_service.health()


@router.get("/info")
async def info() -> Info:
    return inference_service.info()


@router.get("/ready")
async def ready() -> Ready:
    return inference_service.ready()


@router.post("/predict")
async def predict(args: RequestArgs) -> list[Result] | list[EmbeddingLayer]:
    return inference_service.predict(args)
