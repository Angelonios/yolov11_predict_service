from threading import Lock

from ultralytics.models import YOLO


EmbeddingLayer = list[float]
Ready = bool
YOLOLock = tuple[YOLO, Lock]
