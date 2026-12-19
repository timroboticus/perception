"""Object detectors from ONNX files."""

import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from PIL import Image

Array = NDArray[Any]

Decode = Callable[[list[Array]], tuple[Array, Array, Array]]
"""Turns a model's outputs for one picture into boxes (n × 4: left, top, right, bottom in pixels of
the model's input), scores (n) and class numbers (n). Duplicates are removed afterwards."""

GREY = 114


@dataclass(frozen=True)
class Detection:
    name: str
    score: float
    box: tuple[float, float, float, float]
    """Left, top, right, bottom, as shares of the picture's width and height."""

    @property
    def center(self) -> tuple[float, float]:
        left, top, right, bottom = self.box
        return (left + right) / 2, (top + bottom) / 2


@dataclass(frozen=True)
class Seen:
    """What a detector made of one picture."""

    detections: list[Detection]
    model_input: Array
    """Exactly what the model was given: height × width × 3, uint8."""

    def best(self, name: str) -> Detection | None:
        found = [d for d in self.detections if d.name == name]
        return max(found, key=lambda d: d.score, default=None)


def decode_yolo(outputs: list[Array]) -> tuple[Array, Array, Array]:
    """The formats of Ultralytics' YOLO8 to YOLO26: one row per candidate, with or without
    duplicates."""
    rows = outputs[0][0]
    if rows.shape[-1] == 6:
        return rows[:, :4], rows[:, 4], rows[:, 5].astype(int)
    rows = rows.T
    center, size, scores = rows[:, :2], rows[:, 2:4], rows[:, 4:]
    boxes = np.hstack([center - size / 2, center + size / 2])
    return boxes, scores.max(axis=1), scores.argmax(axis=1)


def without_duplicates(boxes: Array, scores: Array, classes: Array, overlap: float) -> list[int]:
    """Keeps the best of boxes of one class that overlap by more than `overlap` (non-maximum
    suppression)."""
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    left = np.argsort(-scores, kind="stable")
    kept = []
    while left.size:
        best, left = int(left[0]), left[1:]
        kept.append(best)
        corner = np.maximum(boxes[best, :2], boxes[left, :2])
        other = np.minimum(boxes[best, 2:], boxes[left, 2:])
        shared = np.prod(np.clip(other - corner, 0, None), axis=1)
        same = classes[left] == classes[best]
        left = left[~(same & (shared > overlap * (area[best] + area[left] - shared)))]
    return kept


class Detector:
    """A detector from an ONNX file that takes one RGB picture as 1 × 3 × height × width, 0 to 1.

    Class names and input size are read from the file if they are in it. For a model with another
    output format, pass `decode`.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        min_score: float = 0.25,
        max_overlap: float = 0.7,
        names: list[str] | None = None,
        size: tuple[int, int] | None = None,
        decode: Decode = decode_yolo,
        threads: int = 0,
    ) -> None:
        """`size` is (height, width). `threads` = 0 uses every core."""
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        available = ort.get_available_providers()
        self._session = ort.InferenceSession(
            str(path), options, providers=[p for p in wanted if p in available]
        )
        self.name = Path(path).stem
        self.min_score = min_score
        self.max_overlap = max_overlap
        self._decode = decode
        model_input = self._session.get_inputs()[0]
        self._input = model_input.name
        meta = self._session.get_modelmeta().custom_metadata_map
        if names is None:
            if "names" not in meta:
                raise ValueError(f"{path} has no class names: pass names=[...]")
            listed = ast.literal_eval(meta["names"])
            names = list(listed.values()) if isinstance(listed, dict) else list(listed)
        self.names = names
        height, width = size or model_input.shape[2:]
        if not (isinstance(height, int) and isinstance(width, int)):
            raise ValueError(f"{path} takes any picture size: pass size=(height, width)")
        self.size = (height, width)

    def _fit(self, picture: Array) -> tuple[Array, float, int, int]:
        """The picture in the middle of the model's input, with its proportions kept."""
        (height, width), (h, w) = self.size, picture.shape[:2]
        scale = min(height / h, width / w)
        new_h, new_w = round(h * scale), round(w * scale)
        if (new_h, new_w) != (h, w):
            resized = Image.fromarray(picture).resize((new_w, new_h), Image.Resampling.BILINEAR)
            picture = np.asarray(resized)
        top, left = (height - new_h) // 2, (width - new_w) // 2
        fitted = np.full((height, width, 3), GREY, np.uint8)
        fitted[top : top + new_h, left : left + new_w] = picture
        return fitted, scale, left, top

    def detect(self, picture: Array) -> Seen:
        """`picture` is height × width × 3, uint8. Best detection first."""
        fitted, scale, left, top = self._fit(picture)
        values = fitted.transpose(2, 0, 1)[None].astype(np.float32) / 255
        outputs = self._session.run(None, {self._input: values})
        boxes, scores, classes = self._decode([np.asarray(o) for o in outputs])
        likely = scores >= self.min_score
        boxes, scores, classes = boxes[likely], scores[likely], classes[likely]
        h, w = picture.shape[:2]
        shares = (boxes - [left, top, left, top]) / scale / [w, h, w, h]
        shares = np.clip(shares, 0.0, 1.0)
        detections = []
        for i in without_duplicates(boxes, scores, classes, self.max_overlap):
            x0, y0, x1, y1 = (float(v) for v in shares[i])
            detections.append(
                Detection(self.names[int(classes[i])], float(scores[i]), (x0, y0, x1, y1))
            )
        return Seen(detections, fitted)
