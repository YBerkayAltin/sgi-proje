import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from capture import capture_bgr, capture_region, select_monitor
from main import app_config, parse_args
from metrics import FpsMeter, FrameMetrics
from preview import show_preview


def test_gui_cli_profile_options_distinguish_explicit_values_from_defaults():
    defaults = parse_args(["--gui"])
    explicit = parse_args(["--gui", "--full-ocr", "--mask-invalid", f"--fps={defaults.fps}",
                           "--sensitive-padding", str(defaults.sensitive_padding)])

    assert defaults.explicit_profile_options == frozenset()
    assert explicit.explicit_profile_options == {"full_ocr", "mask_invalid", "fps", "sensitive_padding"}
    assert explicit.full_ocr and explicit.mask_invalid
    assert explicit.fps == defaults.fps and explicit.sensitive_padding == defaults.sensitive_padding

    launcher_args = parse_args(["--mask-invalid", "--fps=24", "--monitor=2", "--kernel-size=5"], gui_default=True)
    launcher_config = app_config(launcher_args)
    assert launcher_args.gui and launcher_args.mask_invalid
    assert (launcher_config.target_fps, launcher_config.monitor, launcher_config.detection.kernel_size) == (24, 2, 5)

PRIMARY = {"left": 0, "top": 0, "width": 1200, "height": 800}
SECONDARY = {"left": -900, "top": -200, "width": 900, "height": 600}


def test_cli_entry_point_loads():
    result = subprocess.run(
        [sys.executable, "main.py", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=True,
    )

    assert b"--list-monitors" in result.stdout


def test_primary_and_region_on_monitor_with_negative_coordinates():
    desktop = SimpleNamespace(monitors=[{}, SECONDARY, PRIMARY], primary_monitor=PRIMARY)

    assert select_monitor(desktop, None) == PRIMARY
    monitor = select_monitor(desktop, 1)
    assert capture_region(monitor, (10, 30, 90, 60)) == {
        "left": -890, "top": -170, "width": 90, "height": 60,
    }
    with pytest.raises(ValueError):
        capture_region(monitor, (880, 0, 21, 20))


def test_capture_drops_alpha_and_keeps_bgr():
    bgra = np.array([[[10, 20, 30, 255], [40, 50, 60, 0]]], dtype=np.uint8)
    desktop = SimpleNamespace(grab=lambda _: bgra)

    np.testing.assert_array_equal(capture_bgr(desktop, PRIMARY), bgra[:, :, :3])


def test_fps_uses_measured_frame_intervals():
    meter = FpsMeter()

    assert meter.measure(10) is None
    assert meter.measure(10.04) == pytest.approx(25)
    assert meter.measure(10.10) == pytest.approx(20)


def test_preview_draws_green_region_and_hud_and_handles_q(monkeypatch):
    frame = np.zeros((60, 100, 3), dtype=np.uint8)
    metrics = FrameMetrics(2, 1, 3, 25, 1, 0.25)
    displays = []
    monkeypatch.setattr("preview.cv2.imshow", lambda _, image: displays.append(image))
    monkeypatch.setattr("preview.cv2.waitKey", lambda _: ord("q"))

    assert not show_preview(frame, [(20, 10, 30, 20)], metrics, PRIMARY)
    preview = displays[0]
    np.testing.assert_array_equal(preview[52 + 10, 20], (0, 255, 0))
    assert preview[:52].max() > 24
