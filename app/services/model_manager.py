import logging
import os
from pathlib import Path
from threading import Lock

from cachetools import LRUCache

from api.v1.schemas.requests import ModelArgs
from core.config import cfg
from services.wrapper import yolo
from utils.errors import ModelNotFound, PreloadCacheConflict
from utils.types import YOLOLock

logger = logging.getLogger(__name__)


class ModelManager():
    def __init__(
        self,
        models_folder: str,
        cache: int,
        preload: str | None
    ):
        self.models_folder: str = models_folder
        self.cache_size: int = cache
        self.model_cache: LRUCache = LRUCache[str, YOLOLock](maxsize=cache)
        self.preload: str | None = preload
        self.status: bool = False
        self.valid_model_exts: list[str] = [
            ".pt", ".onnx", ".engine", ".mlmodel", ".xml", ".pb", ".tflite", ".ts", ".torchscript"]

    def ready(self, status: bool) -> None:
        self.status = status

    def is_ready(self) -> bool:
        return self.status

    def get_model(self, args: ModelArgs) -> YOLOLock:
        model_name = args.model_name
        if model_name in self.model_cache:
            logger.info(f"Loading model {model_name} from cache.")
            return self.model_cache[model_name]
        return self._load_model(model_name, args.verbose)

    def list_models(self) -> list[str]:
        folder = Path(self.models_folder)
        return [str(f) for f in folder.iterdir() if self._is_model(f)]

    def list_cached_models(self) -> list[str]:
        return [m[0] for m in self.model_cache.items()]

    def preload_models(self) -> None:
        if not self.preload:
            logger.info("No model preloading configured.")
            return
        models = self._parse_preload()
        preload_count = len(models)
        if preload_count > self.cache_size:
            self._preload_cache_error(preload_count, self.model_cache)
        logger.info(f"Preloading models: {self.preload}")
        for model in models:
            self._load_model(model)

    def unload_models(self) -> None:
        self.model_cache.clear()

    def _load_model(self, name: str, verbose: bool = False) -> YOLOLock:
        logger.info(f"Loading model {name}.")
        try:
            path = os.path.join(self.models_folder, name)
            self.model_cache[name] = (yolo.load(path, verbose), Lock())
        except FileNotFoundError:
            self._model_not_found_error(name)
        logger.info(f"Model {name} loaded into cache.")
        return self.model_cache[name]

    def _is_model(self, path: Path) -> bool:
        return path.is_file() and path.suffix.lower() in self.valid_model_exts

    def _parse_preload(self) -> list[str]:
        return [m.strip() for m in self.preload.split(",")]

    def _model_not_found_error(self, model_name: str) -> None:
        logger.error(f"Model {model_name} not found!")
        raise ModelNotFound(model_name)

    def _preload_cache_error(self, preload_count, model_cache) -> None:
        msg = f"Number of models to preload ({preload_count}) exceed the configured cache limit ({model_cache})!"
        logger.error(msg)
        raise PreloadCacheConflict(msg)


model_manager = ModelManager(
    models_folder=cfg.models_folder,
    cache=cfg.cache_size,
    preload=cfg.preload
)
