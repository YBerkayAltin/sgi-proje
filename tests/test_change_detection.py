from dataclasses import replace

import numpy as np
import pytest

from change_detection import ChangeDetector
from config import DetectionConfig

BASE = DetectionConfig(min_area=1, kernel_size=1, analysis_scale=1.0, close_gaps=False)


@pytest.fixture
def frame():
    return np.zeros((80, 100, 3), dtype=np.uint8)


def test_identical_frames(frame):
    detector = ChangeDetector(BASE)
    detector.analyze(frame)

    result = detector.analyze(frame.copy())

    assert result.regions == []
    assert result.changed_ratio == 0


def test_single_rectangle(frame):
    detector = ChangeDetector(BASE)
    detector.analyze(frame)
    frame[12:24, 20:36] = 255

    result = detector.analyze(frame)

    assert result.regions == [(20, 12, 16, 12)]
    assert result.changed_ratio == pytest.approx(16 * 12 / (80 * 100))


def test_independent_rectangles_and_small_change_filter(frame):
    detector = ChangeDetector(replace(BASE, min_area=20))
    detector.analyze(frame)
    frame[5:15, 8:22] = 255
    frame[40:52, 60:76] = 255
    frame[73, 94] = 255

    result = detector.analyze(frame)

    assert result.regions == [(8, 5, 14, 10), (60, 40, 16, 12)]


def test_nearby_rectangles_merge(frame):
    detector = ChangeDetector(replace(BASE, kernel_size=3, close_gaps=True))
    detector.analyze(frame)
    frame[10:20, 10:20] = 255
    frame[10:20, 22:30] = 255

    result = detector.analyze(frame)

    assert result.regions == [(9, 9, 22, 12)]
    assert result.changed_ratio == pytest.approx(180 / (80 * 100))


def test_default_min_area_ignores_single_pixel_even_after_dilation(frame):
    detector = ChangeDetector(DetectionConfig())
    detector.analyze(frame)
    frame[20, 30] = 255

    assert detector.analyze(frame).regions == []


def test_entire_frame_changes(frame):
    detector = ChangeDetector(replace(BASE, kernel_size=5, close_gaps=True))
    detector.analyze(frame)

    result = detector.analyze(np.full_like(frame, 255))

    assert result.regions == [(0, 0, 100, 80)]
    assert result.changed_ratio == 1


def test_first_frame_requests_full_analysis(frame):
    detector = ChangeDetector(replace(BASE, analysis_scale=0.5, min_area=10_000))

    result = detector.analyze(frame)

    assert result.regions == [(0, 0, 100, 80)]
    assert result.changed_ratio == 1


def test_size_change_requests_full_analysis_even_if_scaled_size_is_same():
    detector = ChangeDetector(replace(BASE, analysis_scale=0.5))
    detector.analyze(np.zeros((80, 99, 3), dtype=np.uint8))

    result = detector.analyze(np.zeros((80, 100, 3), dtype=np.uint8))

    assert result.regions == [(0, 0, 100, 80)]


def test_downscaled_coordinates_map_to_original_frame(frame):
    detector = ChangeDetector(replace(BASE, analysis_scale=0.5))
    detector.analyze(frame)
    frame[14:30, 22:42] = 255

    result = detector.analyze(frame)

    assert result.regions == [(22, 14, 20, 16)]


def test_rounded_scale_preserves_right_and_bottom_edges():
    detector = ChangeDetector(replace(BASE, analysis_scale=0.5))
    frame = np.zeros((9, 13, 3), dtype=np.uint8)
    detector.analyze(frame)
    frame[7:9, 11:13] = 255

    result = detector.analyze(frame)

    assert result.regions == [(10, 6, 3, 3)]


@pytest.mark.parametrize(("threshold", "regions"), [
    (19, [(30, 8, 15, 12)]),
    (20, []),
    (30, []),
])
def test_pixel_threshold(frame, threshold, regions):
    detector = ChangeDetector(replace(BASE, pixel_threshold=threshold))
    detector.analyze(frame)
    frame[8:20, 30:45] = 20

    assert detector.analyze(frame).regions == regions
