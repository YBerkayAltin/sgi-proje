import logging
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Literal, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from change_detection import Rectangle
from config import OCR_DEFAULTS, OcrConfig
from sensitive_rules import HIDDEN, PASSWORD_FIELD

Image = NDArray[np.uint8]
Point = tuple[int, int]
Polygon = tuple[Point, Point, Point, Point]
Predict = Callable[[Image], Iterable[Mapping]]

MODEL_ROOT = Path(__file__).resolve().parent / ".ocr-models"
DETECTION_MODEL = "PP-OCRv5_mobile_det"
RECOGNITION_MODEL = "latin_PP-OCRv5_mobile_rec"
_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class OcrWord:
    start: int
    end: int
    bounds: Rectangle


@dataclass(frozen=True)
class OcrText:
    text: str = field(repr=False)
    confidence: float
    polygon: Polygon
    bounds: Rectangle
    words: tuple[OcrWord, ...] | None = None


@dataclass(frozen=True)
class OcrResult:
    texts: tuple[OcrText, ...] = ()
    elapsed_ms: float = 0.0
    prediction_ms: float = 0.0
    model_load_ms: float | None = None
    first_prediction_ms: float | None = None
    input_sizes: tuple[tuple[int, int], ...] = ()
    error: Literal["models_missing", "init", "prediction", "worker"] | None = None
    regions: tuple[Rectangle, ...] | None = None


def paddle_model_dirs() -> tuple[Path, Path]:
    detection_dir = MODEL_ROOT / f"{DETECTION_MODEL}_infer"
    recognition_dir = MODEL_ROOT / f"{RECOGNITION_MODEL}_infer"
    files = ("inference.json", "inference.pdiparams", "inference.yml")
    if not all((directory / file).is_file()
               for directory in (detection_dir, recognition_dir) for file in files):
        raise FileNotFoundError("Yerel OCR model dosyaları eksik.")
    return detection_dir, recognition_dir


def load_paddle(device: Literal["cpu", "gpu"] = "cpu") -> Predict:
    detection_dir, recognition_dir = paddle_model_dirs()

    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    os.environ["PADDLE_PDX_CACHE_HOME"] = str(MODEL_ROOT / "cache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    gpu_options = {}
    if device == "gpu":
        import paddle

        if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
            raise RuntimeError("CUDA OCR aygıtı bulunamadı.")
        paddle.set_device("gpu:0")
        gpu_options = {"text_recognition_batch_size": 32}
    from paddleocr import PaddleOCR

    pipeline = PaddleOCR(
        device="gpu:0" if device == "gpu" else "cpu",
        engine="paddle_static",
        cpu_threads=4 if device == "gpu" else 2,
        enable_mkldnn=False,
        text_detection_model_name=DETECTION_MODEL,
        text_detection_model_dir=str(detection_dir),
        text_recognition_model_name=RECOGNITION_MODEL,
        text_recognition_model_dir=str(recognition_dir),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        return_word_box=True,
        **gpu_options,
    )
    return pipeline.predict


def crop_with_context(box: Rectangle, width: int, height: int, padding: int) -> Rectangle | None:
    x, y, w, h = box
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + w), min(height, y + h)
    if left >= right or top >= bottom:
        return None

    left, top = max(0, left - padding), max(0, top - padding)
    right, bottom = min(width, right + padding), min(height, bottom + padding)
    return left, top, right - left, bottom - top


def prepare_image(image: Image, config: OcrConfig) -> Image:
    if config.scale != 1:
        height, width = image.shape[:2]
        image = cv2.resize(image, (max(1, round(width * config.scale)), max(1, round(height * config.scale))),
                           interpolation=cv2.INTER_AREA if config.scale < 1 else cv2.INTER_CUBIC)
    if config.preprocessing != "original":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if config.preprocessing == "otsu":
            _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return image if image.flags.c_contiguous else np.ascontiguousarray(image)


def parse_texts(raw: Mapping, box: Rectangle, size: tuple[int, int]) -> Iterable[OcrText]:
    left, top, width, height = box
    scaled_width, scaled_height = size
    def map_polygon(points):
        return tuple(
            (left + min(width - 1, max(0, round(float(x) * width / scaled_width))),
             top + min(height - 1, max(0, round(float(y) * height / scaled_height))))
            for x, y in points
        )

    def bounds_for(polygon):
        xs, ys = zip(*polygon)
        return min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1

    texts, scores, polygons = raw["rec_texts"], raw["rec_scores"], raw["rec_polys"]
    word_texts, word_polygons = raw.get("text_word"), raw.get("text_word_region")
    for index, (text, confidence, raw_polygon) in enumerate(zip(texts, scores, polygons, strict=True)):
        polygon = map_polygon(raw_polygon)
        if len(polygon) != 4:
            raise ValueError("OCR dört köşe döndürmedi.")
        words = None
        if word_texts is not None and word_polygons is not None:
            found = []
            cursor = 0
            if index < len(word_texts) and index < len(word_polygons):
                for word, points in zip(word_texts[index], word_polygons[index]):
                    word = "".join(word).strip()
                    if not word:
                        continue
                    start = text.find(word, cursor)
                    if start < 0:
                        continue
                    word_polygon = map_polygon(points)
                    if len(word_polygon) == 4:
                        found.append(OcrWord(start, start + len(word), bounds_for(word_polygon)))
                    cursor = start + len(word)
            words = tuple(found)
        yield OcrText(text, float(confidence), cast(Polygon, polygon), bounds_for(polygon), words)


def overlaps(first: OcrText, second: OcrText) -> bool:
    x, y, w, h = first.bounds
    a, b, u, v = second.bounds
    common = max(0, min(x + w, a + u) - max(x, a)) * max(0, min(y + h, b + v) - max(y, b))
    if common / (w * h + u * v - common) >= 0.8:
        return True
    return (common / min(w * h, u * v) >= 0.6
            and first.text.casefold().strip() == second.text.casefold().strip())


def password_dots(frame: Image, bounds: Rectangle, texts: list[OcrText]) -> Iterable[OcrText]:
    """Find a short, evenly spaced dot row immediately after a standalone password label."""
    _, roi_y, roi_w, roi_h = bounds
    roi_right = bounds[0] + roi_w
    for label in texts:
        if not PASSWORD_FIELD.fullmatch(label.text.strip()):
            continue
        x, y, w, h = label.bounds
        left, right = x+w, min(roi_right, x+w+min(200, 6*h))
        mid = y+h//2
        top, bottom = max(roi_y, mid-h//3), min(roi_y+roi_h, mid+h//3+1)
        if right-left < 16 or bottom-top < 7:
            continue
        if any(left <= bx < right and by <= mid < by+bh for bx, by, _, bh in
               (item.bounds for item in texts if item is not label and not set(item.text.strip()) <= HIDDEN)):
            continue
        gray = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY).astype(np.int16)
        ink = (np.abs(gray-np.median(gray)) >= 75).astype(np.uint8)
        _, _, components, _ = cv2.connectedComponentsWithStats(ink)
        dots = sorted((a, b, u, v) for a, b, u, v, area in components[1:].tolist()
                      if 3 <= u <= 12 and 3 <= v <= 12 and abs(u-v) <= 2 and area * 2 >= u * v)
        if len(dots) < 4 or dots[0][0] > max(24, h):
            continue
        xs, ys, widths, heights = zip(*dots)
        gaps = np.diff(xs)
        if max(ys)-min(ys) > 2 or max(widths)-min(widths) > 2 or max(heights)-min(heights) > 2:
            continue
        if min(gaps) < 4 or max(gaps) > 24 or max(gaps)-min(gaps) > 2:
            continue
        a, b = left+min(xs), top+min(ys)
        c = left+max(px+pw for px, pw in zip(xs, widths))
        d = top+max(py+ph for py, ph in zip(ys, heights))
        yield OcrText("•"*len(dots), label.confidence, ((a,b),(c-1,b),(c-1,d-1),(a,d-1)), (a,b,c-a,d-b))


class OcrEngine:
    def __init__(self, config: OcrConfig = OCR_DEFAULTS, loader: Callable[[], Predict] | None = None, *,
                 skip_blank_regions: bool = False):
        self.config = config
        self.loader = loader or (load_rapid if config.device == "rapid" else
                                 lambda: load_paddle("gpu" if config.device == "gpu" else "cpu"))
        self.predict: Predict | None = None
        self.has_predicted = False
        self.skip_blank_regions = skip_blank_regions

    def scan(self, frame: Image, regions: Sequence[Rectangle] | None = None, *, prepared: bool = False) -> OcrResult:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or frame.size == 0:
            return OcrResult(error="prediction")
        height, width = frame.shape[:2]
        if regions is None:
            boxes = [(0, 0, width, height)]
        else:
            boxes = list(dict.fromkeys(
                box for region in regions
                if (box := crop_with_context(region, width, height, 0 if prepared else self.config.padding)) is not None
            ))
        if not boxes:
            return OcrResult()

        load_ms = None
        if self.predict is None:
            started = perf_counter()
            try:
                self.predict = self.loader()
            except FileNotFoundError:
                return OcrResult(model_load_ms=(perf_counter() - started) * 1000, error="models_missing")
            except Exception:
                _log.exception("OCR motoru başlatılamadı (device=%s)", self.config.device)
                return OcrResult(model_load_ms=(perf_counter() - started) * 1000, error="init")
            load_ms = (perf_counter() - started) * 1000

        started = perf_counter()
        texts = []
        sizes = []
        prediction_ms = 0.0
        first_ms = None
        error = None
        predict = self.predict
        try:
            for left, top, w, h in boxes:
                crop = frame[top:top + h, left:left + w]
                image = prepare_image(crop, self.config)
                size = (image.shape[1], image.shape[0])
                sizes.append(size)
                # A verified regional job still needs one input size per crop.
                if self.skip_blank_regions and prepared and regions is not None and not np.any(crop != crop[0, 0]):
                    continue
                predicting = perf_counter()
                try:
                    pages = list(predict(image))
                    if not pages:
                        raise ValueError("OCR görüntüye ait sonuç döndürmedi.")
                finally:
                    duration = (perf_counter() - predicting) * 1000
                    prediction_ms += duration
                    if not self.has_predicted:
                        first_ms = duration
                        self.has_predicted = True
                bounds = (left, top, w, h)
                recognized = [item for page in pages for item in parse_texts(page, bounds, size)]
                texts.extend(recognized)
                texts.extend(password_dots(frame, bounds, recognized))

            if len(boxes) > 1:
                # ponytail: pairwise checks suit manual scans; index boxes if batches grow large.
                kept: list[OcrText] = []
                for item in sorted(texts, key=lambda text: text.confidence, reverse=True):
                    if not any(overlaps(item, other) for other in kept):
                        kept.append(item)
                texts = kept
        except Exception:
            _log.exception("OCR tahmin adımında beklenmeyen hata (device=%s, kutular=%d)",
                           self.config.device, len(boxes))
            texts = []
            error = "prediction"

        texts.sort(key=lambda item: (item.bounds[1], item.bounds[0]))
        return OcrResult(tuple(texts), (perf_counter() - started) * 1000, prediction_ms,
                         load_ms, first_ms, tuple(sizes), error, tuple(boxes))


def load_rapid() -> Predict:
    from rapid_adapter import RapidPrediction

    return RapidPrediction(MODEL_ROOT / "rapid")
