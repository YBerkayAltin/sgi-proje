"""RAM-only local biometric face detection and recognition using OpenCV YuNet + SFace."""
from __future__ import annotations

import logging
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from ocr import Image
from visual_yolo import YoloHit

_log = logging.getLogger(__name__)

FACE_MODEL_DIR = Path(__file__).resolve().parent / ".ocr-models/face"
YUNET_MODEL = FACE_MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = FACE_MODEL_DIR / "face_recognition_sface_2021dec.onnx"

DEFAULT_FACE_MATCH_THRESHOLD: float = 0.38
DEFAULT_FACE_VETO_THRESHOLD: float = 0.25
DEFAULT_FACE_MARGIN: float = 0.08


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Compute L2-normalized cosine similarity in [-1.0, 1.0]; returns 0.0 for invalid vectors."""
    if not isinstance(first, np.ndarray) or not isinstance(second, np.ndarray):
        return 0.0
    a = np.asarray(first, dtype=np.float32).reshape(-1)
    b = np.asarray(second, dtype=np.float32).reshape(-1)
    if a.size == 0 or a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if not (isfinite(na) and isfinite(nb)) or na <= 1e-8 or nb <= 1e-8:
        return 0.0
    sim = float(np.dot(a, b) / (na * nb))
    if not isfinite(sim):
        return 0.0
    return max(-1.0, min(1.0, sim))


class FaceIdentityVerifier:
    """100% RAM-only local face embedding verifier (YuNet + SFace ONNX)."""

    def __init__(
        self,
        *,
        yunet_path: Path = YUNET_MODEL,
        sface_path: Path = SFACE_MODEL,
        score_threshold: float = 0.62,
        max_gallery_size: int = 8,
    ) -> None:
        self._yunet_path = Path(yunet_path)
        self._sface_path = Path(sface_path)
        self._score_threshold = float(score_threshold)
        self._max_gallery_size = max(1, int(max_gallery_size))
        self._detector = None
        self._recognizer = None
        self._input_size: tuple[int, int] | None = None
        self._enrolled: np.ndarray | None = None
        self._gallery: list[np.ndarray] = []

    @property
    def available(self) -> bool:
        return (
            hasattr(cv2, "FaceDetectorYN")
            and hasattr(cv2, "FaceRecognizerSF")
            and self._yunet_path.is_file()
            and self._sface_path.is_file()
        )

    @property
    def enrolled(self) -> bool:
        return self._enrolled is not None or bool(self._gallery)

    @property
    def gallery_size(self) -> int:
        if self._gallery:
            return len(self._gallery)
        return 1 if self._enrolled is not None else 0

    def reset(self) -> None:
        """Wipe all in-memory enrolled face embeddings immediately."""
        self._enrolled = None
        self._gallery.clear()

    def _ensure_models(self, size: tuple[int, int]) -> bool:
        if not self.available:
            return False
        width, height = size
        if min(width, height) <= 0:
            return False
        try:
            if self._detector is None:
                self._detector = cv2.FaceDetectorYN.create(
                    str(self._yunet_path),
                    "",
                    (width, height),
                    self._score_threshold,
                    0.3,
                    5000,
                )
                self._input_size = (width, height)
            elif self._input_size != (width, height):
                self._detector.setInputSize((width, height))
                self._input_size = (width, height)
            if self._recognizer is None:
                self._recognizer = cv2.FaceRecognizerSF.create(str(self._sface_path), "")
            return True
        except Exception:
            _log.warning("YuNet/SFace modelleri yüklenemedi.", exc_info=True)
            self._detector = None
            self._recognizer = None
            self._input_size = None
            return False

    def detect_faces(self, image: Image) -> list[np.ndarray]:
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            return []
        height, width = image.shape[:2]
        if not self._ensure_models((width, height)) or self._detector is None:
            return []
        try:
            _, faces = self._detector.detect(image)
        except cv2.error:
            return []
        if faces is None or len(faces) == 0:
            return []
        return [np.asarray(row, dtype=np.float32) for row in faces]

    def extract_embedding(self, image: Image, face_row: np.ndarray) -> np.ndarray | None:
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            return None
        height, width = image.shape[:2]
        if not self._ensure_models((width, height)) or self._recognizer is None:
            return None
        try:
            aligned = self._recognizer.alignCrop(image, np.asarray(face_row, dtype=np.float32))
            feat = self._recognizer.feature(aligned)
        except cv2.error:
            return None
        vec = np.asarray(feat, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if not isfinite(norm) or norm <= 1e-8 or not np.isfinite(vec).all():
            return None
        return (vec / norm).astype(np.float32, copy=False)

    def _detect_faces_for_boxes(
        self,
        image: Image,
        boxes: list[tuple[int, int, int, int]],
    ) -> list[np.ndarray]:
        """Run YuNet on the tight upper-body head ROI when smaller than the full frame."""
        height, width = image.shape[:2]
        if boxes and width > 0 and height > 0:
            pad = 16
            x0 = width
            y0 = height
            x1 = 0
            y1 = 0
            for bx, by, bw, bh in boxes:
                if bw <= 0 or bh <= 0:
                    continue
                head_h = max(48, int(round(bh * 0.60)))
                x0 = min(x0, max(0, bx - pad))
                y0 = min(y0, max(0, by - pad))
                x1 = max(x1, min(width, bx + bw + pad))
                y1 = max(y1, min(height, by + head_h + pad))
            rw = x1 - x0
            rh = y1 - y0
            if min(rw, rh) >= 64 and (rw * rh) < int(width * height * 0.65):
                roi = np.ascontiguousarray(image[y0:y1, x0:x1])
                roi_faces = self.detect_faces(roi)
                if roi_faces:
                    shifted: list[np.ndarray] = []
                    for row in roi_faces:
                        adj = row.copy()
                        adj[0] += float(x0)
                        adj[1] += float(y0)
                        if adj.shape[0] >= 14:
                            adj[4:14:2] += float(x0)
                            adj[5:14:2] += float(y0)
                        shifted.append(adj)
                    return shifted
        return self.detect_faces(image)

    def extract_embeddings_for_persons(
        self,
        image: Image,
        persons: list[tuple[YoloHit, np.ndarray]],
    ) -> dict[int, np.ndarray]:
        """Run YuNet on person head ROIs and map each face to a unique overlapping person mask."""
        if not persons or not self.available:
            return {}
        faces = self._detect_faces_for_boxes(image, [hit.bounds for hit, _ in persons])
        if not faces:
            return {}
        height, width = image.shape[:2]
        best_face_by_person: dict[int, tuple[float, np.ndarray]] = {}
        for row in faces:
            x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            score = float(row[14]) if row.shape[0] >= 15 else 1.0
            cx = int(round(x + w * 0.5))
            cy = int(round(y + h * 0.5))
            if not (0 <= cx < width and 0 <= cy < height):
                continue
            owners = [idx for idx, (_, p_mask) in enumerate(persons) if bool(p_mask[cy, cx])]
            if len(owners) == 1:
                owner = owners[0]
            elif len(owners) > 1:
                # When a foreground bystander's torso overlaps the target's face (or vice versa),
                # resolve cleanly only if the face falls uniquely inside one person's upper head zone.
                head_owners = [
                    idx for idx in owners
                    if (cy - persons[idx][0].bounds[1]) <= persons[idx][0].bounds[3] * 0.45
                ]
                if len(head_owners) != 1:
                    continue
                owner = head_owners[0]
            else:
                continue
            prev = best_face_by_person.get(owner)
            if prev is None or score > prev[0]:
                best_face_by_person[owner] = (score, row)

        embeddings: dict[int, np.ndarray] = {}
        for owner, (_, row) in best_face_by_person.items():
            emb = self.extract_embedding(image, row)
            if emb is not None:
                embeddings[owner] = emb
        return embeddings

    def enroll_from_mask(self, image: Image, person_mask: np.ndarray) -> bool:
        """Extract and store a RAM-only face embedding for the selected person mask."""
        if not self.available:
            return False
        faces = self.detect_faces(image)
        if not faces:
            return False
        height, width = image.shape[:2]
        candidates: list[tuple[float, np.ndarray]] = []
        for row in faces:
            x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            score = float(row[14]) if row.shape[0] >= 15 else 1.0
            cx = int(round(x + w * 0.5))
            cy = int(round(y + h * 0.5))
            if 0 <= cx < width and 0 <= cy < height and bool(person_mask[cy, cx]):
                candidates.append((score, row))
        if not candidates:
            return False
        candidates.sort(key=lambda item: item[0], reverse=True)
        emb = self.extract_embedding(image, candidates[0][1])
        if emb is None:
            return False
        self._enrolled = emb
        self._gallery = [emb]
        return True

    def update_gallery(
        self,
        embedding: np.ndarray,
        *,
        min_similarity: float = 0.44,
        max_similarity: float = 0.90,
    ) -> bool:
        """Add a diverse high-confidence pose to the RAM-only gallery for better angle/lighting robustness."""
        if not self.enrolled:
            return False
        if not self._gallery and self._enrolled is not None:
            self._gallery = [self._enrolled]
        if len(self._gallery) >= self._max_gallery_size:
            return False
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if not isfinite(norm) or norm <= 1e-8 or not np.isfinite(vec).all():
            return False
        unit = (vec / norm).astype(np.float32, copy=False)
        best = self.similarity(unit)
        if not (min_similarity <= best <= max_similarity):
            return False
        self._gallery.append(unit)
        return True

    def similarity(self, embedding: np.ndarray) -> float:
        if self._gallery:
            return max(cosine_similarity(ref, embedding) for ref in self._gallery)
        if self._enrolled is None:
            return 0.0
        return cosine_similarity(self._enrolled, embedding)
