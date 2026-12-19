"""Local Screenpipe RF-DETR v11 inference (CC BY-NC 4.0 model weights)."""
from dataclasses import dataclass
from math import ceil, floor
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from change_detection import Rectangle
from rapid_adapter import _cuda_session, load_cuda_dlls
from sensitive import clip


MODEL = Path(__file__).resolve().parent / ".ocr-models/visual/rfdetr_v11.onnx"
CLASSES = ("private_person", "private_email", "private_phone", "private_address", "private_url",
           "private_company", "private_repo", "private_handle", "private_channel", "private_id", "private_date", "secret")
THRESHOLD = .30
TEXT_CLASS_THRESHOLDS = {"private_email": .50, "private_id": .50}
MEAN = np.array((.485, .456, .406), dtype=np.float32)
STD = np.array((.229, .224, .225), dtype=np.float32)


@dataclass(frozen=True)
class VisualHit:
    bounds: Rectangle
    label: str
    score: float


@dataclass(frozen=True)
class VisualResult:
    frame_id: int
    size: tuple[int, int]
    hits: tuple[VisualHit, ...] = ()
    elapsed_ms: float = 0.0
    error: str | None = None
    reused: bool = False


def score_threshold(label):
    return TEXT_CLASS_THRESHOLDS.get(label, THRESHOLD)


def decode(outputs, size):
    boxes, logits = outputs
    if (boxes.ndim != 3 or boxes.shape[0] != 1 or boxes.shape[2] != 4
            or logits.shape != (*boxes.shape[:2], len(CLASSES) + 1)
            or not np.isfinite(boxes).all() or not np.isfinite(logits).all()):
        raise ValueError("Görsel model çıktı biçimi geçersiz.")
    scores = 1 / (1 + np.exp(-np.clip(logits[0, :, :len(CLASSES)], -80, 80)))
    width, height = size
    labels = scores.argmax(axis=1)
    for box, index, score in zip(boxes[0], labels, scores.max(axis=1), strict=True):
        label = CLASSES[index]
        if score < score_threshold(label):
            continue
        cx, cy, w, h = (float(coordinate) for coordinate in box)
        if min(w, h) <= 0:
            raise ValueError("Görsel model kutusu geçersiz.")
        x, y = floor((cx - w/2) * width), floor((cy - h/2) * height)
        right, bottom = ceil((cx + w/2) * width), ceil((cy + h/2) * height)
        bounds = clip((x, y, right-x, bottom-y), size)
        if bounds:
            yield VisualHit(bounds, label, float(score))


RFDETR_ENABLED = False


class VisualDetector:
    def __init__(self, model=MODEL):
        if not RFDETR_ENABLED:
            raise RuntimeError("RF-DETR devre dışı.")
        if not model.is_file():
            raise FileNotFoundError("Yerel Screenpipe ONNX dosyası eksik.")
        executable = Path(os.environ.get("SSG_RAPID_PYTHON") or
                          Path(__file__).resolve().parent / ".venv-rapid/Scripts/python.exe")
        packages = str(executable.resolve().parents[1] / "Lib/site-packages")
        self._libraries = load_cuda_dlls(model.parent)
        sys.path.insert(0, packages)
        try:
            import onnxruntime as ort
        finally:
            sys.path.remove(packages)
        self.session = _cuda_session(ort, model, None)
        (value,) = self.session.get_inputs()
        if value.shape != [1, 3, 512, 512] or value.type != "tensor(float)":
            raise ValueError("Screenpipe v11 giriş biçimi geçersiz.")
        self.input_name = value.name
        self._last_input = None

    def scan(self, frame_id, image):
        started = perf_counter()
        rgb = cv2.cvtColor(cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        size = image.shape[1::-1]
        cached = self._last_input
        if cached is not None and cached[0] == size and np.array_equal(cached[1], rgb):
            return VisualResult(frame_id, size, cached[2], (perf_counter() - started)*1000, reused=True)
        data = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        tensor = np.ascontiguousarray(data.transpose(2, 0, 1)[None])
        hits = tuple(decode(self.session.run(None, {self.input_name: tensor}), size))
        self._last_input = size, rgb, hits
        return VisualResult(frame_id, size, hits, (perf_counter() - started)*1000)
