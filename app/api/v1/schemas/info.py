from pydantic import BaseModel

from core.config import Config


class Info(Config):
    all_models: list[str]
    loaded_models: list[str]


class Ok(BaseModel):
    status: str = "ok"
