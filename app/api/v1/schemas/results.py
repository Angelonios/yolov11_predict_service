from pydantic import BaseModel, Field

from utils.desc import (
    ResultBoxes,
    ResultKeypoints,
    ResultMasks,
    ResultOBB,
    ResultProbs,
    Results,
)


class Boxes(BaseModel):
    data: list[list[float]] = Field(description=ResultBoxes.data)
    xyxy: list[list[float]] = Field(description=ResultBoxes.xyxy)
    conf: list[float] = Field(description=ResultBoxes.conf)
    cls: list[int] = Field(description=ResultBoxes.cls)
    xywh: list[list[float]] = Field(description=ResultBoxes.xywh)
    xyxyn: list[list[float]] = Field(description=ResultBoxes.xyxyn)
    xywhn: list[list[float]] = Field(description=ResultBoxes.xywhn)


class Masks(BaseModel):
    xy: list[list[list[float]]] = Field(description=ResultMasks.xy)
    xyn: list[list[list[float]]] = Field(description=ResultMasks.xyn)


class Probs(BaseModel):
    data: list[float] = Field(description=ResultProbs.data)
    top1: int = Field(description=ResultProbs.top1)
    top1conf: float = Field(description=ResultProbs.top1conf)
    top5: list[int] = Field(description=ResultProbs.top5)
    top5conf: list[float] = Field(description=ResultProbs.top5conf)


class Keypoints(BaseModel):
    data: list[list[list[float]]] = Field(description=ResultKeypoints.data)
    has_visible: bool = Field(description=ResultKeypoints.has_visible)
    xy: list[list[list[float]]] = Field(description=ResultKeypoints.xy)
    xyn: list[list[list[float]]] = Field(description=ResultKeypoints.xyn)
    conf: list[list[float]] = Field(description=ResultKeypoints.conf)


class OBB(BaseModel):
    data: list[list[float]] = Field(description=ResultOBB.data)
    xywhr: list[list[float]] = Field(description=ResultOBB.xywhr)
    conf: list[float] = Field(description=ResultOBB.conf)
    cls: list[int] = Field(description=ResultOBB.cls)
    xyxyxyxy: list[list[list[float]]] = Field(description=ResultOBB.xyxyxyxy)
    xyxyxyxyn: list[list[list[float]]] = Field(description=ResultOBB.xyxyxyxyn)
    xyxy: list[list[float]] = Field(description=ResultOBB.xyxy)


class Result(BaseModel):
    orig_shape: tuple[int, int] = Field(description=Results.orig_shape)
    boxes: Boxes | None = Field(description=Results.boxes)
    masks: Masks | None = Field(description=Results.masks)
    probs: Probs | None = Field(description=Results.probs)
    keypoints: Keypoints | None = Field(description=Results.keypoints)
    obb: OBB | None = Field(description=Results.obb)
    speed: dict[str, float] = Field(description=Results.speed)
    names: dict[int, str] = Field(description=Results.names)
    path: str = Field(description=Results.path)
    save_dir: str | None = Field(description=Results.save_dir)
