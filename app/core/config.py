from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    app_name: str = "YOLO Inference Service"
    app_version: str = "0.0.0"
    app_desc: str = "Isolated YOLO inference container"
    environment: str = "test"
    log_level: str = "INFO"
    log_name: str = "api_log"
    output_folder: str = "results"
    models_folder: str = "models"
    cache_size: int = 1
    preload: str | None = None

    model_config = SettingsConfigDict(env_file=".env")


cfg = Config()
