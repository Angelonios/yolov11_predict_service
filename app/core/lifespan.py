
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI

from services.model_manager import model_manager

logger = logging.getLogger(__name__)


def startup():
    model_manager.preload_models()
    model_manager.ready(True)
    logger.info("App started.")


def shutdown():
    model_manager.ready(False)
    model_manager.unload_models()
    logger.info("App terminated.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    startup()
    yield
    shutdown()
