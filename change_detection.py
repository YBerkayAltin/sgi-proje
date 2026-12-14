from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np
from numpy.typing import NDArray

from config import DetectionConfig

Rectangle = tuple[int, int, int, int]


@dataclass(frozen=True)
class ChangeResult:
    regions: list[Rectangle]
    changed_ratio: float


class ChangeDetector:
    def __init__(self, config: DetectionConfig) -> None:
        self.config = config
        size = config.kernel_size
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        self.previous_gray: NDArray[np.uint8] | None = None
        self.previous_size: tuple[int, int] | None = None

    def analyze(self, frame: NDArray[np.uint8]) -> ChangeResult:
        height, width = frame.shape[:2]
        size = (width, height)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.config.analysis_scale < 1:
            analysis_size = tuple(max(1, round(n * self.config.analysis_scale)) for n in size)
            gray = cv2.resize(gray, analysis_size, interpolation=cv2.INTER_AREA)

        previous = self.previous_gray
        previous_size = self.previous_size
        self.previous_gray = gray
        self.previous_size = size
        if previous is None or size != previous_size:
            return ChangeResult([(0, 0, width, height)], 1.0)

        difference = cv2.absdiff(previous, gray)
        _, mask = cv2.threshold(difference, self.config.pixel_threshold, 255, cv2.THRESH_BINARY)
        changed_pixels = cv2.countNonZero(mask)
        if changed_pixels == 0:
            return ChangeResult([], 0.0)

        merged = cv2.dilate(mask, self.kernel)
        if self.config.close_gaps:
            merged = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, self.kernel)
        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        scale_x = width / gray.shape[1]
        scale_y = height / gray.shape[0]
        regions = []
        for contour in contours:
            x, y, box_width, box_height = cv2.boundingRect(contour)
            box = mask[y:y + box_height, x:x + box_width]
            if cv2.countNonZero(box) * scale_x * scale_y < self.config.min_area:
                continue
            # Map the exclusive right and bottom edges outward for non-integer scales.
            left = x * width // gray.shape[1]
            top = y * height // gray.shape[0]
            right = ceil((x + box_width) * width / gray.shape[1])
            bottom = ceil((y + box_height) * height / gray.shape[0])
            regions.append((left, top, right - left, bottom - top))

        return ChangeResult(sorted(regions), changed_pixels / mask.size)
