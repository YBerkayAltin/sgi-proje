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
        score_threshold: float = 0.75,
    ) -> None:
        self._yunet_path = Path(yunet_path)
        self._sface_path = Path(sface_path)
        self._score_threshold = float(score_threshold)
        self._detector = None
        self._recognizer = None
        self._input_size: tuple[int, int] | None = None
        self._enrolled: np.ndarray | None = None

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
        return self._enrolled is not None

    def reset(self) -> None:
        """Wipe the in-memory enrolled face embedding immediately."""
        self._enrolled = None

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

    def extract_embeddings_for_persons(
        self,
        image: Image,
        persons: list[tuple[YoloHit, np.ndarray]],
    ) -> dict[int, np.ndarray]:
        """Run YuNet once and map each detected face to a unique overlapping person mask."""
        if not persons or not self.available:
            return {}
        faces = self.detect_faces(image)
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
            if len(owners) != 1:
                continue
            owner = owners[0]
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
        return True

    def similarity(self, embedding: np.ndarray) -> float:
        if self._enrolled is None:
            return 0.0
        return cosine_similarity(self._enrolled, embedding)
