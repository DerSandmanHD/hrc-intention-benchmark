"""YOLO detections in unrotated RGB coordinates."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

YOLO_CLASSES = ("apple", "banana", "bottle", "cup", "cell phone")


@dataclass(frozen=True)
class Detection:
    label: str
    box: tuple[float, float, float, float]  # Normalized coordinates in the source RGB frame.


class YoloDetector:
    def __init__(self, weights: Path):
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO11n weights not found: {weights}")
        from ..data import digest

        if digest(weights) != "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1":
            raise ValueError("YOLO checkpoint differs from the verified demo weights")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("YOLO mode requires the optional ultralytics package.") from exc
        self.model = YOLO(str(weights), task="detect")
        self.classes = [int(i) for i, name in self.model.names.items() if name in YOLO_CLASSES]
        missing = sorted(set(YOLO_CLASSES) - set(self.model.names.values()))
        if missing:
            raise ValueError("YOLO weights are missing demo classes: " + ", ".join(missing))

    def __call__(self, rgb):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR if rgb.shape[2] == 3 else cv2.COLOR_RGBA2BGR)
        result = self.model.predict(
            bgr, imgsz=832, device="cpu", conf=0.25, classes=self.classes, verbose=False
        )[0]
        boxes = result.boxes
        return tuple(
            Detection(result.names[int(index)], tuple(np.clip(box, 0, 1).tolist()))
            for index, box in zip(boxes.cls.tolist(), boxes.xyxyn.tolist())
            if np.isfinite(box).all() and box[0] < box[2] and box[1] < box[3]
        )
