
import logging

from torch import Tensor

from api.v1.schemas.info import Info, Ok
from api.v1.schemas.requests import PredictArgs, RequestArgs
from api.v1.schemas.results import Result
from services.model_manager import model_manager
from services.wrapper import yolo
from utils.types import EmbeddingLayer, Ready

logger = logging.getLogger(__name__)


class InferenceService():
    def __init__(self):
        self.do_not_save_crop_tasks: list[str] = ["classify", "obb"]

    def health(self) -> Ok:
        return Ok()

    def info(self) -> Info:
        return Info(
            all_models=model_manager.list_models(),
            loaded_models=model_manager.list_cached_models()
        )

    def ready(self) -> Ready:
        return model_manager.is_ready()

    def predict(self, args: RequestArgs) -> list[Result] | list[EmbeddingLayer]:
        logger.debug(f"Received RequestArgs({args})")
        model, lock = model_manager.get_model(args.model)
        kwargs = self._process_args(args.predict, model.task)
        logger.info(f"Starting inference with {args.model.model_name}.")
        with lock:
            inference_results = model.predict(**kwargs)
        logger.info("Finished inference.")
        return self._process_results(inference_results)

    def _process_results(self, inference_results) -> list[Result] | list[EmbeddingLayer]:
        if all(isinstance(ir, Tensor) for ir in inference_results):
            return [yolo.get_embeddings(ir) for ir in inference_results]
        else:
            return [yolo.get_result(ir) for ir in inference_results]

    def _process_args(self, args: PredictArgs, task: str) -> dict:
        kwargs = args.model_dump()
        if task in self.do_not_save_crop_tasks:
            kwargs["save_crop"] = False
        logger.debug(f"Final PredictArgs({args})")
        return kwargs
