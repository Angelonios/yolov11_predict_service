from pydantic import BaseModel, Field

from core.config import cfg
from utils.desc import Model, Pred, Req


class ModelArgs(BaseModel):
    model_name: str | None = Field("yolo11n.pt", description=Model.model)
    verbose: bool | None = Field(False, description=Model.verbose)


class PredictArgs(BaseModel):
    source: str | None = Field("ultralytics/assets", description=Pred.source)
    conf: float | None = Field(0.25, description=Pred.conf)
    iou: float | None = Field(0.7, description=Pred.iou)
    imgsz: int | tuple | None = Field(640, description=Pred.imgsz)
    rect: bool | None = Field(True, description=Pred.rect)
    half: bool | None = Field(False, description=Pred.half)
    device: str | None = Field(None, description=Pred.device)
    batch: int | None = Field(1, description=Pred.batch)
    max_det: int | None = Field(300, description=Pred.max_det)
    vid_stride: int | None = Field(1, description=Pred.vid_stride)
    stream_buffer: bool | None = Field(False, description=Pred.stream_buffer)
    embed: list[int] | None = Field(None, description=Pred.embed)
    visualize: bool | None = Field(False, description=Pred.visualize)
    augment: bool | None = Field(False, description=Pred.augment)
    agnostic_nms: bool | None = Field(False, description=Pred.ag_nms)
    classes: list[int] | None = Field(None, description=Pred.cls)
    project: str | None = Field(cfg.output_folder, description=Pred.project)
    name: str | None = Field(None, description=Pred.name)
    stream: bool | None = Field(False, description=Pred.stream)
    verbose: bool | None = Field(True, description=Pred.verbose)
    compile: bool | str | None = Field(False, description=Pred.verbose)
    save: bool | None = Field(True, description=Pred.save)
    save_frames: bool | None = Field(False, description=Pred.save_frame)
    save_txt: bool | None = Field(False, description=Pred.save_txt)
    save_conf: bool | None = Field(False, description=Pred.save_conf)
    save_crop: bool | None = Field(True, description=Pred.save_crop)
    show_labels: bool | None = Field(True, description=Pred.show_lb)
    show_conf: bool | None = Field(True, description=Pred.show_conf)
    show_boxes: bool | None = Field(True, description=Pred.show_b)
    line_width: int | None = Field(None, description=Pred.ln_width)


class RequestArgs(BaseModel):
    model: ModelArgs | None = Field(ModelArgs(), description=Req.m_args)
    predict: PredictArgs | None = Field(PredictArgs(), description=Req.p_args)
