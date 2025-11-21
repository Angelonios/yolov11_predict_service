import logging

from fastapi import FastAPI

from api.v1.routes import router
from core.config import cfg
from core.handlers import setup_exception_handlers
from core.lifespan import lifespan
from core.logs import setup_logging

logger = logging.getLogger(__name__)


def init_app() -> FastAPI:

    setup_logging()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=cfg.app_desc,
        lifespan=lifespan
    )

    app.include_router(router, prefix="/api/v1")
    setup_exception_handlers(app)

    return app
