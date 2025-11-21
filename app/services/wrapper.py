import logging

from torch import Tensor
from ultralytics.engine.results import Results
from ultralytics.models import YOLO

from api.v1.schemas.results import Boxes, Keypoints, Masks, OBB, Probs, Result
from utils.types import EmbeddingLayer


logger = logging.getLogger(__name__)


class YoloWrapper():
    def load(self, model_path: str, verbose: bool) -> YOLO:
        return YOLO(model_path, verbose=verbose)

    def get_embeddings(self, result: Tensor) -> EmbeddingLayer:
        return result.cpu().numpy().tolist()

    def get_result(self, result: Results) -> Result:
        return Result(
            orig_shape=result.orig_shape,
            path=result.path,
            names=result.names,
            boxes=self._get_boxes(result),
            masks=self._get_masks(result),
            probs=self._get_probs(result),
            keypoints=self._get_keypoints(result),
            obb=self._get_obb(result),
            speed=result.speed,
            save_dir=result.save_dir,
        )

    def _get_boxes(self, results: Results) -> Boxes | None:
        if not results.boxes:
            return None
        b = results.cpu().numpy().boxes
        return Boxes(
            data=b.data.tolist(),
            xyxy=b.xyxy.tolist(),
            conf=b.conf.tolist(),
            cls=b.cls.tolist(),
            xywh=b.xywh.tolist(),
            xyxyn=b.xyxyn.tolist(),
            xywhn=b.xywhn.tolist(),
        )

    def _get_masks(self, results: Results) -> Masks | None:
        if not results.masks:
            return None
        m = results.masks
        return Masks(
            xy=[c.tolist() for c in m.xy],
            xyn=[c.tolist() for c in m.xyn]
        )

    def _get_probs(self, results: Results) -> Probs | None:
        if not results.probs:
            return None
        p = results.cpu().numpy().probs
        return Probs(
            data=p.data.tolist(),
            top1=p.top1,
            top1conf=p.top1conf.item(),
            top5=p.top5,
            top5conf=p.top5conf.tolist()
        )

    def _get_keypoints(self, result: Results) -> Keypoints | None:
        if not result.keypoints:
            return None
        k = result.cpu().numpy().keypoints
        return Keypoints(
            data=[d.tolist() for d in k.data],
            has_visible=k.has_visible,
            xy=[c.tolist() for c in k.xy],
            xyn=[c.tolist() for c in k.xyn],
            conf=k.conf.tolist()
        )

    def _get_obb(self, result: Results) -> OBB | None:
        if not result.obb:
            return None
        o = result.cpu().numpy().obb
        return OBB(
            data=[d.tolist() for d in o.data],
            xywhr=[b.tolist() for b in o.xywhr],
            conf=o.conf.tolist(),
            cls=o.cls.tolist(),
            xyxyxyxy=[b.tolist() for b in o.xyxyxyxy],
            xyxyxyxyn=[b.tolist() for b in o.xyxyxyxyn],
            xyxy=[b.tolist() for b in o.xyxy],
        )


yolo = YoloWrapper()
