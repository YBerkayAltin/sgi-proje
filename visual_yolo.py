"""Local YOLO / YOLOE ONNX inference for screen and webcam privacy protection."""
from concurrent.futures import Executor
from dataclasses import dataclass, field
import ctypes
import json
from math import ceil, floor, isfinite
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from change_detection import Rectangle
from ocr import Image
from rapid_adapter import CUDA_DLLS, _cuda_session, load_cuda_dlls, set_cuda_cache
from sensitive import clip, intersection_area


YOLO_MODEL_DIR = Path(__file__).resolve().parent / ".ocr-models/yolo"
YOLO_MODEL = YOLO_MODEL_DIR / "yoloe_privacy_seg.onnx"
YOLO_META = YOLO_MODEL_DIR / "yoloe_privacy_seg.json"
SCREEN_FACE_MODEL = YOLO_MODEL_DIR.parent / "face/face_detection_yunet_2023mar.onnx"
YOLO_CLASSES = (
    "face",
    "qr_code",
    "credit_card",
    "id_card",
    "cell_phone",
    "person",
    "laptop",
    "screen",
)
YOLO_PROMPTS = (
    "human face",
    "qr code",
    "credit card",
    "id card",
    "cell phone",
    "person",
    "laptop",
    "computer monitor",
)
SCREEN_YOLO_DEFAULTS = frozenset({"face", "qr_code", "credit_card", "id_card"})
YOLO_THRESHOLD = 0.30
YOLO_CLASS_THRESHOLDS: dict[str, float] = {
    "qr_code": 0.25,
    "credit_card": 0.30,
    "id_card": 0.30,
    "face": 0.30,
}


def yolo_score_threshold(label: str) -> float:
    return YOLO_CLASS_THRESHOLDS.get(label, YOLO_THRESHOLD)


@dataclass(frozen=True)
class YoloHit:
    bounds: Rectangle
    label: str
    score: float
    mask: np.ndarray | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class YoloResult:
    frame_id: int
    size: tuple[int, int]
    hits: tuple[YoloHit, ...] = ()
    elapsed_ms: float = 0.0
    error: str | None = None
    reused: bool = False


def letterbox(image: Image, target_size: int = 640) -> tuple[np.ndarray, np.ndarray, float, int, int]:
    """Resize BGR image preserving aspect ratio into a (target_size, target_size) RGB canvas and NCHW float32 tensor."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("YOLO giriş karesi geçersiz.")
    height, width = image.shape[:2]
    if min(width, height, target_size) <= 0:
        raise ValueError("YOLO giriş boyutu geçersiz.")
    scale = min(target_size / width, target_size / height)
    new_w = max(1, min(target_size, round(width * scale)))
    new_h = max(1, min(target_size, round(height * scale)))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    padded = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = rgb
    tensor = cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, swapRB=False, crop=False)
    return padded, tensor, float(scale), int(pad_x), int(pad_y)


def _clip_mapped_box(x1: float, y1: float, x2: float, y2: float, size: tuple[int, int],
                     scale: float, pad_x: int, pad_y: int) -> Rectangle | None:
    if not (isfinite(x1) and isfinite(y1) and isfinite(x2) and isfinite(y2)):
        raise ValueError("YOLO kutu koordinatı geçersiz.")
    ox1 = floor((x1 - pad_x) / scale)
    oy1 = floor((y1 - pad_y) / scale)
    ox2 = ceil((x2 - pad_x) / scale)
    oy2 = ceil((y2 - pad_y) / scale)
    if ox2 <= ox1 or oy2 <= oy1:
        return None
    return clip((ox1, oy1, ox2 - ox1, oy2 - oy1), size)


def _decode_instance_mask(coeffs: np.ndarray, proto: np.ndarray, bounds: Rectangle,
                          size: tuple[int, int], scale: float, pad_x: int, pad_y: int,
                          input_size: int) -> np.ndarray:
    width, height = size
    bx, by, bw, bh = bounds
    _, mh, mw = proto.shape
    sx = (scale * mw) / input_size
    sy = (scale * mh) / input_size
    ox = (bx + 0.5) * sx + pad_x * (mw / input_size) - 0.5
    oy = (by + 0.5) * sy + pad_y * (mh / input_size) - 0.5
    # Crop proto to the exact bilinear neighborhood sampled by warpAffine (bit-exact with full proto).
    px0 = min(mw - 1, max(0, floor(ox) - 1))
    py0 = min(mh - 1, max(0, floor(oy) - 1))
    px1 = max(px0 + 1, min(mw, ceil(ox + (bw - 1) * sx) + 2))
    py1 = max(py0 + 1, min(mh, ceil(oy + (bh - 1) * sy) + 2))
    sub_proto = proto[:, py0:py1, px0:px1]
    logits = np.tensordot(coeffs.astype(np.float32, copy=False), sub_proto, axes=(0, 0))
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))
    inv = np.array([
        [sx, 0.0, ox - px0],
        [0.0, sy, oy - py0],
    ], dtype=np.float32)
    roi_prob = cv2.warpAffine(
        prob, inv, (bw, bh),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    full = np.zeros((height, width), dtype=bool)
    full[by:by + bh, bx:bx + bw] = roi_prob >= 0.5
    full.setflags(write=False)
    return full


def decode_yolo_outputs(
    outputs,
    size: tuple[int, int],
    *,
    classes: tuple[str, ...] = YOLO_CLASSES,
    scale: float = 1.0,
    pad_x: int = 0,
    pad_y: int = 0,
    input_size: int = 640,
    iou_threshold: float = 0.45,
    decode_masks: bool = False,
) -> tuple[YoloHit, ...]:
    """Decode Ultralytics ONNX detection/segmentation tensors (standard or NMS-free) into clipped YoloHits."""
    if not outputs:
        raise ValueError("YOLO çıktısı boş.")
    if not isfinite(scale) or scale <= 0 or pad_x < 0 or pad_y < 0 or input_size <= 0:
        raise ValueError("YOLO ölçekleme parametreleri geçersiz.")
    raw_pred = np.asarray(outputs[0])
    if raw_pred.ndim != 3 or raw_pred.shape[0] != 1 or not np.isfinite(raw_pred).all():
        raise ValueError("YOLO çıktı biçimi geçersiz.")

    proto = None
    nm = 0
    if len(outputs) >= 2 and outputs[1] is not None:
        raw_proto = np.asarray(outputs[1])
        if raw_proto.ndim != 4 or raw_proto.shape[0] != 1:
            raise ValueError("YOLO maske prototipi geçersiz.")
        nm = raw_proto.shape[1]
        if decode_masks:
            if not np.isfinite(raw_proto).all():
                raise ValueError("YOLO maske prototipi geçersiz.")
            proto = raw_proto[0].astype(np.float32, copy=False)

    num_classes = len(classes)
    dim1, dim2 = raw_pred.shape[1], raw_pred.shape[2]
    candidates: list[tuple[Rectangle, str, float, np.ndarray | None]] = []

    if dim1 in (4 + num_classes, 4 + num_classes + nm):
        # Standard Ultralytics layout: [1, 4 + C (+ nm), N]
        pred = raw_pred[0].T  # (N, 4 + C + nm)
        has_masks = dim1 == 4 + num_classes + nm
        if pred.size:
            boxes_xywh = pred[:, :4]
            scores_mat = pred[:, 4:4 + num_classes]
            cls_ids = scores_mat.argmax(axis=1)
            cls_scores = scores_mat[np.arange(len(pred)), cls_ids]
            min_thresh = min((yolo_score_threshold(name) for name in classes), default=YOLO_THRESHOLD)
            keep_mask = cls_scores >= min_thresh
            indices = np.flatnonzero(keep_mask)
            by_class: dict[int, list[int]] = {}
            for idx in indices:
                cid = int(cls_ids[idx])
                label = classes[cid]
                score = float(cls_scores[idx])
                if not isfinite(score) or score > 1.0 or score < yolo_score_threshold(label):
                    if not isfinite(score) or score < 0 or score > 1.0:
                        raise ValueError("YOLO güven skoru geçersiz.")
                    continue
                if min(float(boxes_xywh[idx, 2]), float(boxes_xywh[idx, 3])) <= 0:
                    raise ValueError("YOLO model kutusu geçersiz.")
                by_class.setdefault(cid, []).append(int(idx))

            for cid, class_indices in by_class.items():
                label = classes[cid]
                nms_boxes = []
                nms_scores = []
                for idx in class_indices:
                    cx, cy, w, h = (float(v) for v in boxes_xywh[idx])
                    nms_boxes.append([cx - w / 2.0, cy - h / 2.0, w, h])
                    nms_scores.append(float(cls_scores[idx]))
                kept = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, yolo_score_threshold(label), iou_threshold)
                if len(kept) == 0:
                    continue
                for k in np.asarray(kept).reshape(-1):
                    idx = class_indices[int(k)]
                    cx, cy, w, h = (float(v) for v in boxes_xywh[idx])
                    bounds = _clip_mapped_box(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0,
                                              size, scale, pad_x, pad_y)
                    if bounds is None:
                        continue
                    coeffs = pred[idx, 4 + num_classes:] if has_masks else None
                    candidates.append((bounds, label, float(cls_scores[idx]), coeffs))
    elif dim2 in (6, 6 + nm):
        # End-to-end NMS-free layout: [1, K, 6 (+ nm)] -> [x1, y1, x2, y2, score, class_id, ...]
        pred = raw_pred[0]
        has_masks = dim2 == 6 + nm
        for row in pred:
            x1, y1, x2, y2, score, raw_cid = (float(v) for v in row[:6])
            if score <= 0 and x1 == 0 and y1 == 0 and x2 == 0 and y2 == 0:
                continue
            if not isfinite(score) or score < 0 or score > 1.0:
                raise ValueError("YOLO güven skoru geçersiz.")
            cid = int(round(raw_cid))
            if cid < 0 or cid >= num_classes or abs(raw_cid - cid) > 1e-3:
                raise ValueError("YOLO sınıf kimliği geçersiz.")
            label = classes[cid]
            if score < yolo_score_threshold(label):
                continue
            if x2 <= x1 or y2 <= y1:
                raise ValueError("YOLO model kutusu geçersiz.")
            bounds = _clip_mapped_box(x1, y1, x2, y2, size, scale, pad_x, pad_y)
            if bounds is None:
                continue
            coeffs = row[6:] if has_masks else None
            candidates.append((bounds, label, score, coeffs))
    else:
        raise ValueError("YOLO çıktı boyutları sınıf sayısıyla eşleşmiyor.")

    candidates.sort(key=lambda item: item[2], reverse=True)
    hits: list[YoloHit] = []
    for bounds, label, score, coeffs in candidates:
        mask = None
        if decode_masks and proto is not None and coeffs is not None and len(coeffs) == nm:
            mask = _decode_instance_mask(coeffs, proto, bounds, size, scale, pad_x, pad_y, input_size)
        hits.append(YoloHit(bounds, label, score, mask))
    return tuple(hits)


def _iou(first: Rectangle, second: Rectangle) -> float:
    inter = intersection_area(first, second)
    if inter <= 0:
        return 0.0
    union = first[2] * first[3] + second[2] * second[3] - inter
    return inter / union if union > 0 else 0.0


_QR_DETECTOR = cv2.QRCodeDetector()
_QR_ARUCO_DETECTOR = cv2.QRCodeDetectorAruco() if hasattr(cv2, "QRCodeDetectorAruco") else None


def _quads_to_qr_hits(points, size: tuple[int, int], *, padding: int = 4) -> list[YoloHit]:
    hits: list[YoloHit] = []
    if points is None:
        return hits
    for quad in np.asarray(points, dtype=np.float32):
        if quad.shape != (4, 2) or not np.isfinite(quad).all():
            continue
        x0 = floor(float(quad[:, 0].min()))
        y0 = floor(float(quad[:, 1].min()))
        x1 = ceil(float(quad[:, 0].max()))
        y1 = ceil(float(quad[:, 1].max()))
        if x1 <= x0 or y1 <= y0:
            continue
        bounds = clip((x0, y0, x1 - x0, y1 - y0), size, padding)
        if bounds is not None:
            hits.append(YoloHit(bounds, "qr_code", 0.99))
    return hits


def detect_qr_codes(image: Image) -> tuple[YoloHit, ...]:
    """Detect light, dark-mode, small, and logo-embedded QR codes via Aruco + legacy OpenCV detectors."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        return ()
    size = image.shape[1::-1]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    inverted = cv2.bitwise_not(gray)
    candidates: list[YoloHit] = []
    detectors = ((_QR_ARUCO_DETECTOR, gray), (_QR_ARUCO_DETECTOR, inverted), (_QR_DETECTOR, gray))
    for detector, surface in detectors:
        if detector is None:
            continue
        try:
            found, points = detector.detectMulti(surface)
        except cv2.error:
            continue
        if found and points is not None:
            candidates.extend(_quads_to_qr_hits(points, size))
    deduped: list[YoloHit] = []
    for hit in candidates:
        if any(_iou(hit.bounds, other.bounds) >= 0.5 for other in deduped):
            continue
        deduped.append(hit)
    return tuple(deduped)


def _merge_qr_hits(model_hits: tuple[YoloHit, ...], qr_hits: tuple[YoloHit, ...]) -> tuple[YoloHit, ...]:
    if not qr_hits:
        return model_hits
    merged = list(model_hits)
    for qr in qr_hits:
        if any(hit.label == "qr_code" and _iou(hit.bounds, qr.bounds) >= 0.5 for hit in merged):
            continue
        merged.append(qr)
    return tuple(merged)


def _load_yolo_cuda_dlls(model_root: Path):
    if os.name == "nt":
        torch_lib = Path(sys.prefix) / "Lib/site-packages/torch/lib"
        if torch_lib.is_dir() and all((torch_lib / name).is_file() for name in CUDA_DLLS):
            set_cuda_cache(model_root)
            lib_str = str(torch_lib.resolve())
            os.environ["PATH"] = os.pathsep.join((lib_str, os.environ.get("PATH", "")))
            handle = os.add_dll_directory(lib_str)
            return [handle], [ctypes.WinDLL(str(torch_lib / name)) for name in CUDA_DLLS]
    return load_cuda_dlls(model_root)


class YoloDetector:
    def __init__(self, model: Path = YOLO_MODEL, *, meta: Path | None = YOLO_META, device: str = "cuda"):
        if not model.is_file():
            raise FileNotFoundError("Yerel YOLO ONNX dosyası eksik.")
        self.classes = YOLO_CLASSES
        self.input_size = 640
        if meta is not None and meta.is_file():
            data = json.loads(meta.read_text(encoding="utf-8"))
            if "classes" in data:
                self.classes = tuple(data["classes"])
            if "imgsz" in data:
                self.input_size = int(data["imgsz"])

        executable = Path(os.environ.get("SSG_RAPID_PYTHON") or
                          Path(__file__).resolve().parent / ".venv-rapid/Scripts/python.exe")
        packages = str(executable.resolve().parents[1] / "Lib/site-packages")
        self._libraries = _load_yolo_cuda_dlls(model.parent) if device == "cuda" else None
        sys.path.insert(0, packages)
        try:
            import onnxruntime as ort
        finally:
            sys.path.remove(packages)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.enable_mem_pattern = True
        sess_opts.enable_cpu_mem_arena = True

        if device == "cuda":
            use_trt = os.environ.get("SSG_YOLO_TRT", os.environ.get("SSG_RAPID_TRT", "0")).strip().lower() in ("1", "true", "yes")
            trt_cache = (model.parent / "trt-cache") if use_trt else None
            self.session = _cuda_session(ort, model, sess_opts, trt_cache=trt_cache)
        elif device == "cpu":
            self.session = ort.InferenceSession(str(model), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        else:
            raise ValueError("YOLO aygıtı yalnızca 'cuda' veya 'cpu' olabilir.")

        (value,) = self.session.get_inputs()
        expected = [1, 3, self.input_size, self.input_size]
        if value.shape != expected or value.type != "tensor(float)":
            raise ValueError("YOLO giriş biçimi geçersiz.")
        self.input_name = value.name
        self._last_input = None
        self._face_detector = None
        self._screen_face_model = SCREEN_FACE_MODEL if SCREEN_FACE_MODEL.is_file() else None

    def _screen_faces(self, image: Image) -> tuple[YoloHit, ...]:
        model = getattr(self, "_screen_face_model", None)
        if model is None:
            return ()
        width, height = image.shape[1::-1]
        # Bound the CPU-only secondary face pass. QR and OCR keep the original
        # input, and the primary YOLOE pass uses its normal model resolution.
        scale = min(1.0, 960 / max(width, height))
        if scale < 1:
            image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
        size = image.shape[1::-1]
        sx, sy = width / size[0], height / size[1]
        if self._face_detector is None:
            self._face_detector = cv2.FaceDetectorYN.create(str(model), "", size, 0.75)
        self._face_detector.setInputSize(size)
        _, faces = self._face_detector.detect(image)
        if faces is None:
            return ()
        hits = []
        for row in faces:
            x, y, w, h = map(float, row[:4])
            score = float(row[-1])
            if not all(map(isfinite, (x, y, w, h, score))) or not 0.75 <= score <= 1 or min(w, h) <= 0:
                continue
            left, top = floor(x * sx), floor(y * sy)
            bounds = clip((left, top, ceil((x + w) * sx) - left, ceil((y + h) * sy) - top), (width, height))
            if bounds is not None:
                hits.append(YoloHit(bounds, "face", score))
        return tuple(hits)

    def scan(self, frame_id: int, image: Image, *, include_masks: bool = False,
             qr_fallback: bool = True, qr_executor: Executor | None = None) -> YoloResult:
        started = perf_counter()
        size = image.shape[1::-1]
        input_size = getattr(self, "input_size", 640)
        classes = getattr(self, "classes", YOLO_CLASSES)
        cached = self._last_input
        screen_faces = not include_masks and getattr(self, "_screen_face_model", None) is not None
        # Face and QR fallbacks also see details lost when YOLO downsizes its input.
        full_res = screen_faces or qr_fallback
        if not full_res:
            padded, tensor, scale, pad_x, pad_y = letterbox(image, input_size)
        if (cached is not None and cached[0] == size and cached[1] == bool(include_masks)
                and cached[2] == bool(qr_fallback)
                and np.array_equal(cached[3], image if full_res else padded)):
            return YoloResult(frame_id, size, cached[4], (perf_counter() - started) * 1000, reused=True)

        pending = qr_executor.submit(detect_qr_codes, image) if qr_executor and qr_fallback else None
        try:
            if full_res:
                padded, tensor, scale, pad_x, pad_y = letterbox(image, input_size)
            outputs = self.session.run(None, {self.input_name: tensor})
            hits = decode_yolo_outputs(
                outputs, size, classes=classes, scale=scale, pad_x=pad_x, pad_y=pad_y,
                input_size=input_size, decode_masks=include_masks,
            )
            faces = self._screen_faces(image) if screen_faces else ()
        finally:
            qr_hits = pending.result() if pending is not None else None
        if qr_fallback:
            hits = _merge_qr_hits(hits, qr_hits if qr_hits is not None else detect_qr_codes(image))
        if screen_faces:
            hits += tuple(face for face in faces if not any(
                hit.label == "face" and intersection_area(hit.bounds, face.bounds) == face.bounds[2] * face.bounds[3]
                for hit in hits))
        self._last_input = size, bool(include_masks), bool(qr_fallback), image.copy() if full_res else padded, hits
        return YoloResult(frame_id, size, hits, (perf_counter() - started) * 1000)
