"""Unit and integration tests for Stage 1 1080p 30Hz synthetic stream benchmark and timing hooks."""

from __future__ import annotations

from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest

import capture_session
from config import OcrConfig
from masking import MaskPolicy
from ocr import OcrResult, OcrText
from ocr_worker import Scan
from regional import RegionalConfig, region_view
from safe_frame import CaptureSource, FrameState, SafeFrameManager
from sensitive_rules import Category, Status, find_matches
import stream_benchmark as bench


def test_plan_ms_and_safe_metrics_plan_ms_are_recorded():
    size = (160, 80)
    source = CaptureSource("synthetic", (0, 0, *size), (0, 0, *size))
    manager = SafeFrameManager(source, MaskPolicy(), regional=RegionalConfig(enabled=True, motion=True))
    image = np.full((size[1], size[0], 3), 240, dtype=np.uint8)
    plan = manager.plan(image)
    assert plan.plan_ms >= 0.0
    assert plan.compared_at > 0.0

    t0 = perf_counter()
    assert manager.queue(1, t0, plan=plan, captured_done_at=t0 + 0.001)
    assert manager.begin(1)
    scan = Scan(
        frame_id=1,
        image=image.copy(),
        regional=False,
        result=OcrResult(input_sizes=(size,), elapsed_ms=1.5),
        capture_fps=30.0,
        started_at=perf_counter(),
        finished_at=perf_counter(),
        owns_image=True,
    )
    assert manager.complete(scan)
    out = manager.output()
    assert out.state == FrameState.PROCESSED
    assert out.metrics is not None
    assert out.metrics.plan_ms == pytest.approx(plan.plan_ms)


def test_capture_session_on_publish_receives_approved_view(monkeypatch):
    published = []

    class InstantWorker:
        device = "cpu"
        fallback = False
        preparing = False
        ready = True
        model_state = "ready"
        gpu_name = None
        busy = False

        def __init__(self, _config):
            self._job = None

        def submit(self, frame_id, captured, image, *_args, **_kwargs):
            self._job = Scan(
                frame_id=frame_id,
                image=image.copy(),
                regional=False,
                result=OcrResult(input_sizes=(image.shape[1::-1],), elapsed_ms=0.5),
                capture_fps=30.0,
                started_at=perf_counter(),
                finished_at=perf_counter(),
                owns_image=True,
            )
            self.busy = True
            return True

        def poll(self, *_args):
            if self._job is not None:
                ready, self._job = self._job, None
                self.busy = False
                return ready
            return None

        def close(self):
            pass

    class DummyDesktop:
        def close(self):
            pass

    monkeypatch.setattr(capture_session, "OcrWorker", InstantWorker)
    monkeypatch.setattr(capture_session, "MSS", DummyDesktop)
    monkeypatch.setattr(
        capture_session,
        "resolve_source",
        lambda _c: ({"left": 0, "top": 0, "width": 16, "height": 8, "unique_id": "S1"},) * 2,
    )
    monkeypatch.setattr(capture_session, "capture_bgr", lambda *_: np.full((8, 16, 3), 200, dtype=np.uint8))
    monkeypatch.setattr(capture_session, "share_overlaps", lambda *_: False)

    session = capture_session.CaptureSession(
        60, OcrConfig(), MaskPolicy(), on_publish=lambda view: published.append(view)
    )
    try:
        session.configure(capture_session.SourceChoice(1, "S1"))
        deadline = perf_counter() + 3.0
        while perf_counter() < deadline:
            if any(v.output is not None and v.output.frame_id is not None for v in published):
                break
        assert any(v.output is not None and v.output.frame_id is not None for v in published)
    finally:
        session.shutdown()
        session.join()


@pytest.mark.parametrize("name", bench.ALL_SCENARIOS)
def test_synthetic_1080p_scenarios_are_lossless_deterministic_and_labeled(name):
    builder = bench.SCENARIO_BUILDERS[name]
    s1 = builder(frame_count=12, target_hz=30.0)
    s2 = builder(frame_count=12, target_hz=30.0)

    assert s1.size == (1920, 1080)
    assert len(s1.frames) == 12
    assert s1.sample_catalog
    if name == "typing":
        assert any(item["sample_id"] == "typing-pass-live" and item["visible_frames"] > 0 for item in s1.sample_catalog)
    assert np.array_equal(s1.initial.image, s2.initial.image)

    for f1, f2 in zip(s1.frames, s2.frames, strict=True):
        assert f1.image.shape == (1080, 1920, 3)
        assert f1.image.dtype == np.uint8
        assert not f1.image.flags.writeable
        assert np.array_equal(f1.image, f2.image)
        assert f1.gold == f2.gold
        # No pure black (0,0,0) pixels inside unmasked synthetic gold boxes.
        for g in f1.gold:
            for box in g.boxes:
                patch_bgr = region_view(f1.image, box)
                assert not np.any(np.all(patch_bgr == 0, axis=2))


def test_pixel_coverage_and_capture_matching():
    captures = [
        bench.CaptureEvent(1, 1, 1, 10.000, 10.002, 10.003),
        bench.CaptureEvent(2, 2, 2, 10.033, 10.035, 10.036),
    ]
    assert bench.match_capture_event(10.001, captures) == captures[0]
    assert bench.match_capture_event(10.034, captures) == captures[1]
    assert bench.match_capture_event(9.500, captures) is None

    img = np.full((40, 80, 3), 240, dtype=np.uint8)
    g1 = bench.LabeledGold("s1", Category.IBAN, "TR12", Status.VERIFIED, ((10, 10, 20, 10),))
    g2 = bench.LabeledGold("s2", Category.EMAIL, "a@b.invalid", Status.CANDIDATE, ((40, 10, 20, 10),))
    img[10:20, 10:30] = 0
    img[10:15, 40:60] = 0
    rows = bench._pixel_coverage_for_frame(img, (g1, g2))
    assert rows[0]["status"] == "full" and rows[0]["leaked_pixels"] == 0
    assert rows[1]["status"] == "partial" and rows[1]["leaked_pixels"] == 100

    agg = bench._aggregate_pixel_coverage([rows])
    assert agg["full"] == 1 and agg["partial"] == 1 and agg["missed"] == 0 and agg["leaked_instances"] == 1


def test_run_benchmark_end_to_end_with_mock_worker_and_markdown_report():
    class MockOcrWorker:
        device = "cpu"
        fallback = False
        preparing = False
        ready = True
        model_state = "ready"
        gpu_name = "SyntheticMockGPU"

        def __init__(self, _config):
            self._job = None

        @property
        def busy(self):
            return self._job is not None

        def submit(self, frame_id, captured, image, regions=None, **_kwargs):
            started = perf_counter()
            expected = tuple(regions) if regions is not None else ((0, 0, image.shape[1], image.shape[0]),)
            sizes = tuple((w, h) for _, _, w, h in expected)
            # Emit one anchor text box per full scan so SafeFrameManager works normally.
            texts = (
                OcrText(
                    "Sentetik satir",
                    0.99,
                    ((40, 20), (200, 20), (200, 40), (40, 40)),
                    (40, 20, 160, 20),
                ),
            ) if regions is None else ()
            res = OcrResult(texts=texts, elapsed_ms=2.0, prediction_ms=1.5, input_sizes=sizes, regions=regions)
            self._job = Scan(
                frame_id=frame_id,
                image=image.copy(),
                regional=regions is not None,
                result=res,
                capture_fps=30.0,
                started_at=started,
                finished_at=perf_counter(),
                owns_image=True,
            )
            return True

        def poll(self, *_args):
            if self._job is not None:
                ready, self._job = self._job, None
                return ready
            return None

        def close(self):
            pass

    with patch.object(capture_session, "OcrWorker", MockOcrWorker):
        results = bench.run_benchmark(
            scenarios=("scroll", "tab_switch"),
            seconds=0.35,
            target_hz=30.0,
            ocr_device="cpu",
        )

    assert "YAPAY 1080P OTURUM" in results["disclaimer"]
    assert set(results["scenarios"]) == {"scroll", "tab_switch"}
    for name in ("scroll", "tab_switch"):
        sc = results["scenarios"][name]
        assert sc["funnel"]["source_slots"] > 0
        assert sc["funnel"]["approved_distinct_frames"] > 0
        accepted_count = sc["funnel"]["complete_attempts"] - sc["funnel"]["rejected_scans"]
        assert sc["funnel"]["approved_distinct_frames"] <= accepted_count
        assert sc["funnel"]["approved_distinct_frames"] >= max(1, accepted_count - 1)
        assert sc["funnel"]["effective_unique_source_frames"] <= sc["funnel"]["source_distinct_frames"]
        assert sc["latency_ms"]["stages_approved"]["plan_ms"] is not None
        assert sc["sample_labels"]

    report = bench.render_markdown_report(results)
    assert "gercek canli masaustu" in report.lower()
    assert "`scroll`" in report and "`tab_switch`" in report
    assert "Örnek Etiket Kataloğu" in report
