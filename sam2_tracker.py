"""Verifiable selected-person tracking interface and official SAM 2.1 Tiny backend."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import importlib.util
import logging
from math import isfinite
from operator import index
from pathlib import Path
from time import perf_counter
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from change_detection import Rectangle
from masking import require_box, require_image, require_mask
from ocr import Image

_log = logging.getLogger(__name__)


SAM2_MODEL_DIR = Path(__file__).resolve().parent / ".ocr-models/sam2"
SAM2_TINY_CHECKPOINT = SAM2_MODEL_DIR / "sam2.1_hiera_tiny.pt"
SAM2_TINY_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
SAM2_TINY_OFFICIAL_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"
SAM2_TINY_HF_REPO = "facebook/sam2.1-hiera-tiny"
SAM2_MIN_CHECKPOINT_BYTES = 1_000_000


class TrackStatus(StrEnum):
    UNINITIALIZED = "uninitialized"
    TRACKED = "tracked"
    LOST = "lost"
    AMBIGUOUS = "ambiguous"
    FAILED = "failed"


class Sam2BackendUnavailableError(RuntimeError):
    """Raised when official SAM 2.1 Tiny runtime dependencies or weights are missing."""


@dataclass(frozen=True)
class TrackerPrompt:
    """Initial prompt used to enroll the single allowed person."""

    box: Rectangle | None = None
    points: tuple[tuple[int, int], ...] = ()
    point_labels: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.box is not None:
            if len(self.box) != 4 or any(isinstance(v, (bool, np.bool_)) for v in self.box):
                raise ValueError("Takip kutusu 4 tam sayı koordinat içermeli.")
            x, y, w, h = map(index, self.box)
            if w <= 0 or h <= 0:
                raise ValueError("Takip kutusu boyutları pozitif olmalı.")
            object.__setattr__(self, "box", (x, y, w, h))

        norm_points: list[tuple[int, int]] = []
        for point in self.points:
            if len(point) != 2 or any(isinstance(v, (bool, np.bool_)) for v in point):
                raise ValueError("Takip noktaları (x, y) tam sayı çifti olmalı.")
            norm_points.append((index(point[0]), index(point[1])))
        object.__setattr__(self, "points", tuple(norm_points))

        norm_labels: list[int] = []
        for label in self.point_labels:
            if isinstance(label, (bool, np.bool_)) or index(label) not in (0, 1):
                raise ValueError("Nokta etiketleri yalnızca 0 veya 1 olabilir.")
            norm_labels.append(index(label))
        object.__setattr__(self, "point_labels", tuple(norm_labels))

        if len(self.points) != len(self.point_labels):
            raise ValueError("Takip noktaları ve etiket sayıları eşit olmalı.")
        if self.box is None and not any(label == 1 for label in self.point_labels):
            raise ValueError("Seçili kişi için en az bir kutu veya pozitif nokta gerekli.")

    def validate_for_size(self, size: tuple[int, int]) -> None:
        width, height = size
        if min(width, height) <= 0:
            raise ValueError("Kare boyutu pozitif olmalı.")
        if self.box is not None:
            require_box(self.box, size)
        for px, py in self.points:
            if not (0 <= px < width and 0 <= py < height):
                raise ValueError("Takip noktası kare sınırları dışında.")


@dataclass(frozen=True)
class TrackResult:
    frame_id: int
    size: tuple[int, int]
    status: TrackStatus
    mask: np.ndarray | None = field(default=None, repr=False, compare=False)
    score: float = 0.0
    elapsed_ms: float = 0.0
    backend: str = "unknown"
    real_model: bool = False
    error: str | None = None


@dataclass(frozen=True)
class TrackerBackendStatus:
    backend: str
    available: bool
    real_model: bool
    device: str | None
    checkpoint: Path | None
    config_name: str | None
    official_source: str
    missing: tuple[str, ...]
    reason: str


@runtime_checkable
class PersonTracker(Protocol):
    backend_name: str
    is_real_model: bool

    def select_target(self, frame_id: int, image: Image, prompt: TrackerPrompt) -> TrackResult:
        ...

    def track(self, frame_id: int, image: Image) -> TrackResult:
        ...

    def reset(self) -> None:
        ...


def seal_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Validate a 2D boolean mask and return an independent read-only copy."""
    require_mask(mask, size)
    copied = np.array(mask, dtype=np.bool_, copy=True)
    copied.setflags(write=False)
    return copied


def validate_track_result(
    result: TrackResult,
    *,
    expected_frame_id: int,
    expected_size: tuple[int, int],
    min_score: float = 0.50,
    min_area_px: int = 64,
    max_area_ratio: float = 0.95,
) -> tuple[bool, str | None, np.ndarray | None]:
    """Fail-closed validation of any tracker output before it can form an allow_mask."""
    if not isinstance(result, TrackResult):
        return False, "tracker_invalid", None
    if type(result.frame_id) is not int or result.frame_id != expected_frame_id:
        return False, "tracker_frame_mismatch", None
    if result.size != expected_size:
        return False, "tracker_size_mismatch", None
    if result.error is not None:
        return False, "tracker_error", None
    if not isinstance(result.status, TrackStatus):
        return False, "tracker_invalid", None
    if result.status == TrackStatus.UNINITIALIZED:
        return False, "target_uninitialized", None
    if result.status == TrackStatus.LOST:
        return False, "track_lost", None
    if result.status == TrackStatus.AMBIGUOUS:
        return False, "track_ambiguous", None
    if result.status == TrackStatus.FAILED:
        return False, "tracker_error", None

    if not isfinite(result.score) or result.score < 0.0 or result.score > 1.0:
        return False, "tracker_invalid", None
    if result.score < min_score:
        return False, "track_low_confidence", None

    if result.mask is None:
        return False, "tracker_invalid", None
    try:
        sealed = seal_mask(result.mask, expected_size)
    except ValueError:
        return False, "tracker_invalid", None

    width, height = expected_size
    area = int(np.count_nonzero(sealed))
    if area < min_area_px:
        return False, "track_lost", None
    if area > width * height * max_area_ratio:
        return False, "tracker_invalid", None
    return True, None, sealed


def probe_sam2_tiny(
    checkpoint: Path = SAM2_TINY_CHECKPOINT,
    *,
    device: str = "cuda",
) -> TrackerBackendStatus:
    """Inspect whether official Meta SAM 2.1 Tiny (facebookresearch/sam2 + PyTorch + checkpoint) is usable."""
    if device not in ("cuda", "cpu"):
        return TrackerBackendStatus(
            backend="sam2.1_hiera_tiny",
            available=False,
            real_model=True,
            device=device,
            checkpoint=checkpoint,
            config_name=SAM2_TINY_CONFIG,
            official_source=f"{SAM2_TINY_HF_REPO} ({SAM2_TINY_OFFICIAL_URL})",
            missing=(f"invalid_device:{device}",),
            reason="SAM 2.1 Tiny aygıtı yalnızca 'cuda' veya 'cpu' olabilir.",
        )

    missing: list[str] = []
    has_torch = importlib.util.find_spec("torch") is not None
    if not has_torch:
        missing.append("torch")
    if importlib.util.find_spec("sam2") is None:
        missing.append("sam2 (facebookresearch/sam2)")

    if not checkpoint.is_file():
        missing.append(f"checkpoint:{checkpoint}")
    else:
        try:
            if checkpoint.stat().st_size < SAM2_MIN_CHECKPOINT_BYTES:
                missing.append(f"checkpoint_too_small:{checkpoint}")
        except OSError:
            missing.append(f"checkpoint_unreadable:{checkpoint}")

    if has_torch and device == "cuda":
        try:
            import torch
            if not torch.cuda.is_available():
                missing.append("torch_cuda")
            else:
                cap = torch.cuda.get_device_capability(0)
                needed_arch = f"sm_{cap[0]}{cap[1]}"
                archs = torch.cuda.get_arch_list()
                if archs and needed_arch not in archs and not any(a.startswith("compute_") for a in archs):
                    missing.append(f"torch_cuda_arch:{needed_arch}")
        except Exception as exc:
            missing.append(f"torch_import_error:{type(exc).__name__}")

    if missing:
        reason = (
            "Resmi SAM 2.1 Tiny arka ucu bu ortamda kullanılamıyor; eksikler: "
            + ", ".join(missing)
        )
        return TrackerBackendStatus(
            backend="sam2.1_hiera_tiny",
            available=False,
            real_model=True,
            device=device,
            checkpoint=checkpoint,
            config_name=SAM2_TINY_CONFIG,
            official_source=f"{SAM2_TINY_HF_REPO} ({SAM2_TINY_OFFICIAL_URL})",
            missing=tuple(missing),
            reason=reason,
        )

    return TrackerBackendStatus(
        backend="sam2.1_hiera_tiny",
        available=True,
        real_model=True,
        device=device,
        checkpoint=checkpoint,
        config_name=SAM2_TINY_CONFIG,
        official_source=f"{SAM2_TINY_HF_REPO} ({SAM2_TINY_OFFICIAL_URL})",
        missing=(),
        reason="Resmi SAM 2.1 Tiny çalışma zamanı ve ağırlık dosyası hazır.",
    )


def _mask_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return None
    return float(cols.mean()), float(rows.mean())


def _mask_to_prompt_box_and_point(
    mask: np.ndarray,
    *,
    expand_ratio: float = 0.05,
    min_expand_px: int = 4,
    velocity: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Derive a motion-expanded prompt box and multi-point interior anchors to prevent recursive shrinkage."""
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return None
    height, width = mask.shape[:2]
    x0, x1 = int(cols.min()), int(cols.max())
    y0, y1 = int(rows.min()), int(rows.max())
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)

    pad_x = max(min_expand_px, int(round(bw * expand_ratio)))
    pad_y = max(min_expand_px, int(round(bh * expand_ratio)))
    vx, vy = velocity
    # Dampened motion extrapolation clipped to avoid overshooting into bystanders.
    shift_x = int(round(max(-bw * 0.25, min(bw * 0.25, vx * 0.5))))
    shift_y = int(round(max(-bh * 0.25, min(bh * 0.25, vy * 0.5))))

    bx0 = max(0, x0 - pad_x + min(0, shift_x))
    by0 = max(0, y0 - pad_y + min(0, shift_y))
    bx1 = min(width - 1, x1 + pad_x + max(0, shift_x))
    by1 = min(height - 1, y1 + pad_y + max(0, shift_y))
    box = np.array([bx0, by0, bx1, by1], dtype=np.float32)

    # Sample up to 3 interior positive anchors: deepest core + upper/lower torso points.
    points_list: list[tuple[int, int]] = []
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    core_idx = int(np.argmax(dist))
    core_y, core_x = divmod(core_idx, width)
    points_list.append((int(core_x), int(core_y)))

    if bh >= 32 and rows.size >= 128:
        for frac in (0.28, 0.72):
            target_y = y0 + int(round(bh * frac))
            band = np.flatnonzero(np.abs(rows - target_y) <= max(2, bh // 16))
            if band.size > 0:
                bx = int(round(float(cols[band].mean())))
                by = int(round(float(rows[band].mean())))
                if mask[by, bx] and all(abs(bx - px) + abs(by - py) >= 8 for px, py in points_list):
                    points_list.append((bx, by))

    points = np.array(points_list, dtype=np.float32)
    labels = np.ones(len(points_list), dtype=np.int32)
    return box, points, labels


class Sam2TinyTracker:
    """Official Meta SAM 2.1 Tiny (`facebookresearch/sam2`) selected-person tracker backend.

    Requires official `torch`, `sam2`, and `sam2.1_hiera_tiny.pt` weights. Never silently
    substitutes a mock or heuristic tracker when the official backend is unavailable.
    """

    backend_name = "sam2.1_hiera_tiny"
    is_real_model = True

    def __init__(
        self,
        checkpoint: Path = SAM2_TINY_CHECKPOINT,
        *,
        config: str = SAM2_TINY_CONFIG,
        device: str = "cuda",
        min_score: float = 0.50,
        min_continuity_iou: float = 0.10,
        min_area_ratio: float = 0.40,
        max_area_ratio: float = 2.10,
    ) -> None:
        status = probe_sam2_tiny(checkpoint, device=device)
        if not status.available:
            raise Sam2BackendUnavailableError(status.reason)

        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self._torch = torch
        self._device = device
        self._min_score = float(min_score)
        self._min_continuity_iou = float(min_continuity_iou)
        self._min_area_ratio = float(min_area_ratio)
        self._max_area_ratio = float(max_area_ratio)
        self._model = build_sam2(config, str(checkpoint), device=device)
        self._predictor = SAM2ImagePredictor(self._model)
        self._last_mask: np.ndarray | None = None
        self._last_size: tuple[int, int] | None = None
        self._last_logits: np.ndarray | None = None
        self._last_centroid: tuple[float, float] | None = None
        self._velocity: tuple[float, float] = (0.0, 0.0)

    def reset(self) -> None:
        self._last_mask = None
        self._last_size = None
        self._last_logits = None
        self._last_centroid = None
        self._velocity = (0.0, 0.0)

    def _run_predict(
        self,
        image: Image,
        *,
        box: np.ndarray | None,
        points: np.ndarray | None,
        labels: np.ndarray | None,
        mask_input: np.ndarray | None = None,
        multimask_output: bool = False,
        reference_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, np.ndarray | None]:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        torch = self._torch
        ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self._device == "cuda"
            else torch.no_grad()
        )
        predict_kwargs: dict[str, object] = {
            "point_coords": points,
            "point_labels": labels,
            "box": box,
            "multimask_output": multimask_output,
        }
        if mask_input is not None:
            predict_kwargs["mask_input"] = mask_input
        with torch.inference_mode(), ctx:
            self._predictor.set_image(rgb)
            masks, scores, low_res = self._predictor.predict(**predict_kwargs)
        if masks is None or len(masks) == 0 or scores is None or len(scores) == 0:
            raise ValueError("SAM 2.1 Tiny maske üretemedi.")
        best_idx = int(np.argmax(scores))
        if reference_mask is not None and len(masks) > 1:
            best_rank = -1.0
            for idx in range(len(masks)):
                sc = float(scores[idx])
                if not isfinite(sc):
                    continue
                cand = np.asarray(masks[idx]) > 0.5
                inter = int(np.count_nonzero(cand & reference_mask))
                union = int(np.count_nonzero(cand | reference_mask))
                iou = inter / union if union > 0 else 0.0
                rank = min(1.0, max(0.0, sc)) * (0.45 + 0.55 * iou)
                if rank > best_rank:
                    best_rank = rank
                    best_idx = idx
        raw_mask = np.asarray(masks[best_idx]) > 0.5
        score = float(scores[best_idx])
        if isfinite(score) and score > 1.0:
            score = 1.0
        logits = None
        if low_res is not None and len(low_res) > best_idx:
            cand_logits = np.asarray(low_res[best_idx], dtype=np.float32)
            if cand_logits.ndim == 2 and cand_logits.shape == (256, 256) and np.isfinite(cand_logits).all():
                logits = cand_logits[None, :, :]
        return raw_mask, score, logits

    def select_target(self, frame_id: int, image: Image, prompt: TrackerPrompt) -> TrackResult:
        started = perf_counter()
        size = image.shape[1::-1]
        require_image(image, size)
        prompt.validate_for_size(size)

        box = None
        if prompt.box is not None:
            x, y, w, h = prompt.box
            box = np.array([x, y, x + w - 1, y + h - 1], dtype=np.float32)
        points = np.array(prompt.points, dtype=np.float32) if prompt.points else None
        labels = np.array(prompt.point_labels, dtype=np.int32) if prompt.point_labels else None

        try:
            raw_mask, score, logits = self._run_predict(
                image, box=box, points=points, labels=labels, multimask_output=True
            )
            sealed = seal_mask(raw_mask, size)
        except Exception as exc:
            _log.warning("SAM 2.1 hedef seçimi başarısız (frame=%s)", frame_id, exc_info=True)
            self.reset()
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.FAILED,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=True,
                error=f"{type(exc).__name__}: {exc}",
            )

        if not isfinite(score) or score < self._min_score or not np.any(sealed):
            self.reset()
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.LOST,
                score=score if isfinite(score) else 0.0,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=True,
            )

        self._last_mask = sealed
        self._last_size = size
        self._last_logits = logits
        self._last_centroid = _mask_centroid(sealed)
        self._velocity = (0.0, 0.0)
        return TrackResult(
            frame_id=frame_id,
            size=size,
            status=TrackStatus.TRACKED,
            mask=sealed,
            score=score,
            elapsed_ms=(perf_counter() - started) * 1000.0,
            backend=self.backend_name,
            real_model=True,
        )

    def track(self, frame_id: int, image: Image) -> TrackResult:
        started = perf_counter()
        size = image.shape[1::-1]
        require_image(image, size)
        if self._last_mask is None or self._last_size != size:
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.UNINITIALIZED,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=True,
            )

        velocity = getattr(self, "_velocity", (0.0, 0.0))
        derived = _mask_to_prompt_box_and_point(self._last_mask, velocity=velocity)
        if derived is None:
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.LOST,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=True,
            )

        box, point, label = derived
        last_logits = getattr(self, "_last_logits", None)
        try:
            raw_mask, score, logits = self._run_predict(
                image,
                box=box,
                points=point,
                labels=label,
                mask_input=last_logits,
                multimask_output=True,
                reference_mask=self._last_mask,
            )
            sealed = seal_mask(raw_mask, size)
        except Exception as exc:
            _log.warning("SAM 2.1 takip adımı başarısız (frame=%s)", frame_id, exc_info=True)
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.FAILED,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=True,
                error=f"{type(exc).__name__}: {exc}",
            )

        if not isfinite(score) or score < self._min_score or not np.any(sealed):
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.LOST,
                score=score if isfinite(score) else 0.0,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=True,
            )

        prev_area = int(np.count_nonzero(self._last_mask))
        new_area = int(np.count_nonzero(sealed))
        area_ratio = new_area / prev_area if prev_area > 0 else 0.0
        min_area_ratio = getattr(self, "_min_area_ratio", 0.40)
        max_area_ratio = getattr(self, "_max_area_ratio", 2.10)

        inter = int(np.count_nonzero(sealed & self._last_mask))
        union = int(np.count_nonzero(sealed | self._last_mask))
        iou = inter / union if union > 0 else 0.0
        if iou < self._min_continuity_iou or not (min_area_ratio <= area_ratio <= max_area_ratio):
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.AMBIGUOUS,
                score=score,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=True,
            )

        new_centroid = _mask_centroid(sealed)
        prev_centroid = getattr(self, "_last_centroid", None)
        if new_centroid is not None and prev_centroid is not None:
            self._velocity = (new_centroid[0] - prev_centroid[0], new_centroid[1] - prev_centroid[1])
        else:
            self._velocity = (0.0, 0.0)
        self._last_centroid = new_centroid
        self._last_logits = logits
        self._last_mask = sealed
        return TrackResult(
            frame_id=frame_id,
            size=size,
            status=TrackStatus.TRACKED,
            mask=sealed,
            score=score,
            elapsed_ms=(perf_counter() - started) * 1000.0,
            backend=self.backend_name,
            real_model=True,
        )
