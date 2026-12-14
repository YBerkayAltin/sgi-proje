import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect, QSettings, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from capture_session import SessionView, SourceChoice
from gui import ControlWindow
from gui_tools import physical_box
from masking import MaskPolicy
from ocr import OcrResult
from ocr_worker import Scan
from safe_frame import CaptureSource, FrameState, SafeFrameManager
from sensitive_eval import block
from sensitive_rules import Category
from share_window import ShareWindow


@pytest.fixture(scope="module")
def qt():
    previous = os.environ.get("QT_QPA_PLATFORM")
    os.environ["QT_QPA_PLATFORM"] = os.getenv("SSG_STAGE14_QPA", "offscreen")
    application = QApplication.instance() or QApplication([])
    yield application
    if previous is None:
        del os.environ["QT_QPA_PLATFORM"]
    else:
        os.environ["QT_QPA_PLATFORM"] = previous


def source(name="a", size=(160, 80)):
    bounds = (0, 0, *size)
    return CaptureSource(name, bounds, bounds)


def approve(manager, frame_id=1, color=(10, 20, 230), mask=True):
    width, height = manager.source.size
    image = np.full((height, width, 3), color, np.uint8)
    size = (width, height)
    texts = (block("Parola: Demo-Stage5!", (width // 4, height // 4, width // 2, height // 2)),) if mask else ()
    assert manager.queue(frame_id, perf_counter() - 3)
    assert manager.begin(frame_id)
    assert manager.complete(Scan(frame_id, image, False, OcrResult(texts, elapsed_ms=4200, input_sizes=(size,)), None))
    return manager.output()


@pytest.fixture
def share(qt):
    window = ShareWindow()
    window.resize(400, 300)
    window.show()
    qt.processEvents()
    yield window
    window.close()


def pixel(window, x, y):
    return window.grab().toImage().pixelColor(x, y)


def test_window_starts_black_and_uses_separate_native_top_level(share):
    assert share.isWindow() and share.parent() is None
    assert pixel(share, 50, 70) == QColor("black")


def test_only_approved_bgr_pixels_render_with_black_mask_and_letterboxing(share):
    manager = SafeFrameManager(source(), MaskPolicy(padding=0))
    share.present(approve(manager))
    assert pixel(share, 40, 100) == QColor(230, 20, 10)
    assert pixel(share, 200, 150) == QColor("black")
    assert pixel(share, 200, 20) == QColor("black")
    assert pixel(share, 200, 280) == QColor("black")
    share.resize(533, 265)
    assert pixel(share, 266, 132) == QColor("black")
    assert pixel(share, 8, 25) == QColor(230, 20, 10)


def test_rendering_rejects_raw_array_and_unsealed_pixels(share):
    raw = np.full((80, 160, 3), 255, np.uint8)
    with pytest.raises(TypeError):
        share.present(raw)
    approved = approve(SafeFrameManager(source()))
    share.present(replace(approved, image=raw))
    assert pixel(share, 50, 80) == QColor("black")


def test_pending_and_failed_ocr_hold_the_same_rendered_pixels(share):
    manager = SafeFrameManager(source())
    first = approve(manager)
    share.present(first)
    assert manager.queue(2, perf_counter()) and manager.begin(2)
    share.present(manager.output())
    assert pixel(share, 20, 90) == QColor(230, 20, 10)
    unapproved = np.full((80, 160, 3), 255, np.uint8)
    assert not manager.complete(Scan(2, unapproved, False, OcrResult(error="prediction"), None))
    share.present(manager.output())
    assert pixel(share, 20, 90) == QColor(230, 20, 10)


def test_resolution_change_blanks_output_and_rejects_stale_results(share):
    manager = SafeFrameManager(source())
    first = approve(manager)
    share.present(first)
    manager.change_source(source("b", (80, 160)))
    share.present(manager.output())
    share.present(first)
    assert pixel(share, 20, 90) == QColor("black")
    share.present(approve(manager, 2, (19, 210, 23), mask=False))
    assert pixel(share, 200, 90) == QColor(23, 210, 19)
    assert pixel(share, 20, 90) == QColor("black")


def test_full_screen_and_restore_keep_same_window(share, qt):
    QTest.keyClick(share, Qt.Key.Key_F11)
    qt.processEvents()
    assert share.isFullScreen()
    QTest.keyClick(share, Qt.Key.Key_Escape)
    qt.processEvents()
    assert not share.isFullScreen()


class FakeSession:
    def __init__(self):
        self.view = SessionView()
        self.choices = []
        self.exits = 0
        self.alive = True

    def snapshot(self):
        return self.view

    def configure(self, choice):
        self.choices.append(choice)
        self.view = SessionView(status="starting" if choice else "stopped")

    def set_regional(self, enabled):
        self.regional = enabled
        self.view = SessionView(status="starting")

    def set_motion(self, enabled):
        self.motion = enabled

    def set_visual(self, enabled):
        self.visual = enabled

    def set_smart_fields(self, enabled):
        self.smart_fields = enabled

    def set_ocr_device(self, device):
        self.view = SessionView(self.view.output, status="preparing", ocr_device=device)

    def set_capture_backend(self, backend):
        self.view = SessionView(self.view.output, status="starting", capture_backend=backend)

    def set_share_window(self, handle):
        self.handle = handle

    def set_preview_window(self, handle):
        self.preview_handle = handle

    def suspend(self, *, blackout=False):
        self.view = replace(self.view, status="panic" if blackout else "paused",
                            output=None if blackout else self.view.output)

    def resume(self):
        self.view = replace(self.view, status="starting")

    def apply_profile(self, *preferences, padding, include_invalid, fps, visual_categories=None):
        self.preferences = preferences
        self.visual_categories = visual_categories
        self.view = replace(self.view, output=None)
        self.selected_categories = preferences[-1]
        self.mask_options = padding, include_invalid
        self.target_fps = fps

    def rehearsal(self):
        return getattr(self, "rehearsal_sample", None)

    def set_visual_categories(self, categories):
        self.visual_categories = categories

    def set_categories(self, categories):
        self.selected_categories = categories
        self.view = replace(self.view, output=None)

    def set_mask_options(self, padding, invalid):
        self.mask_options = padding, invalid

    def set_target_fps(self, fps):
        self.target_fps = fps

    def set_manual_masks(self, source, boxes):
        if source != self.view.source:
            return False
        self.manual = boxes
        self.view = replace(self.view, output=None)
        return True

    def shutdown(self):
        self.exits += 1

    def is_alive(self):
        return self.alive


@pytest.fixture
def control(qt):
    session = FakeSession()
    choices = [("Ekran 1", SourceChoice(1, "test1")), ("Ekran 2", SourceChoice(2, "test2"))]
    window = ControlWindow(session, choices, 0)
    window.show()
    yield window, session
    session.alive = False
    window.close()


def test_open_close_and_reopen_share_keeps_session_and_approval(control):
    window, session = control
    window.start_capture()
    window.open_share()
    assert window.share.isVisible()
    session.view = SessionView(approve(SafeFrameManager(source()), mask=False), 28.0, "running")
    window.refresh()
    window.share.close()
    assert not window.share.isVisible()
    window.open_share()
    assert pixel(window.share, window.share.width() // 2, window.share.height() // 2) == QColor(230, 20, 10)
    assert len(session.choices) == 1 and session.exits == 0


def test_minimized_share_stays_out_of_overlap_check_until_restored(control, qt):
    window, session = control
    window._timer.stop()
    window.open_share()
    assert session.handle == int(window.share.winId())

    window.share.showMinimized()
    qt.processEvents()
    assert window.share.isMinimized() and session.handle is None
    window.refresh()
    assert session.handle is None

    window.share.showNormal()
    qt.processEvents()
    assert not window.share.isMinimized()
    assert session.handle == int(window.share.winId())


def test_source_change_and_stop_blank_the_share_synchronously(control):
    window, session = control
    window.start_capture()
    window.open_share()
    session.view = SessionView(approve(SafeFrameManager(source()), mask=False), 28.0, "running")
    window.refresh()
    window.source.setCurrentIndex(1)
    assert session.choices[-1].number == 2
    assert pixel(window.share, 50, 50) == QColor("black")
    window.stop_capture()
    assert session.choices[-1] is None and not window.running


def test_live_profile_selection_blacks_out_both_surfaces(control):
    window, session = control
    window.show()
    window.start_capture()
    window.open_share()
    active = replace(source(), window=True)
    session.view = SessionView(approve(SafeFrameManager(active), mask=False), status="running", source=active)
    window.refresh()
    assert not window.share._image.isNull() and not window.preview._image.isNull()
    choices = tuple(session.choices)
    window.protection_profile.setCurrentIndex(window.protection_profile.findData("high"))
    assert window.share._image.isNull() and window.preview._image.isNull()
    assert window.running and tuple(session.choices) == choices


def test_control_shows_separate_capture_and_update_rates_and_frame_ages(control):
    window, session = control
    output = approve(SafeFrameManager(source()))
    session.view = SessionView(replace(output, state=FrameState.ANALYZING,
                                       metrics=replace(output.metrics, update_ms=4000)), 28.3, "running")
    window.refresh()
    assert window.capture_fps.text() == "28.3 FPS"
    assert "0.250 Hz" in window.update_rate.text()
    assert window.ocr_time.text() == "4.20 sn"
    assert window.status.text() == "OCR devam ediyor"
    assert float(window.image_age.text().split()[0]) >= 3
    assert window.approval_age.text() != "—"


def test_control_reports_real_approval_metadata_and_blanks_on_mode_change(control):
    window, session = control
    window.start_capture()
    window.open_share()
    output = approve(SafeFrameManager(source()))
    session.view = SessionView(output, 21, "running", "yakalama")
    window.refresh()
    assert window.capture_status.text() == "Yakalanıyor"
    assert window.last_approved.text().count(":") == 2
    assert window.finding_count.text() == "1 tespit · 1 maske"
    assert window.last_error.text() == "Ekran yakalanamadı"
    window.ocr_mode.setCurrentIndex(1)
    assert not session.regional
    assert pixel(window.share, 50, 50) == QColor("black")


def test_overview_telemetry_and_failure_notice_belong_to_control_only(control, qt):
    window, session = control
    output = approve(SafeFrameManager(source()))
    session.view = SessionView(output, capture_fps=28.3, approved_fps=2.4, status="running")
    window.refresh()
    assert window.summary_values["share"].text() == "2.4"
    assert window.summary_values["capture"].text() == "28.3"
    assert window.summary_values["ocr"].text() == "4200 ms"
    assert window.summary_values["masks"].text() == "1"
    assert window.summary_values["age"].text() == window.image_age.text()
    assert window.telemetry.window() is window
    assert window.telemetry.window() is not window.share
    assert not window.analysis_notice.isVisible()
    qt.processEvents()
    assert window.telemetry.geometry().bottom() < window.preview.geometry().top()
    preview_geometry = window.preview.geometry()
    session.view = replace(session.view, output=replace(output, state=FrameState.FAILED,
                           failure="Hassas alan kapsamı"), last_error="yakalama")
    window.refresh()
    assert window.analysis_notice.isVisible()
    assert "Önceki hassas alan doğrulanamadı" in window.analysis_notice.text()
    assert "Son onaylı görüntü" in window.analysis_notice.text()
    session.view = replace(session.view, output=replace(output, state=FrameState.FAILED,
                           frame_id=None, metrics=None, failure="OCR"))
    window.refresh()
    assert "İlk onaya kadar paylaşım siyah" in window.analysis_notice.text()
    session.view = replace(session.view, output=replace(output, metrics=replace(output.metrics, guarded_count=1)))
    window.refresh()
    assert window.guarded_count.text() == "1"
    assert "1 alan, temizlendiği doğrulanana kadar" in window.analysis_notice.text()
    qt.processEvents()
    assert window.preview.geometry() == preview_geometry
    session.view = replace(session.view, output=output, last_error=None)
    window.refresh()
    assert not window.analysis_notice.isVisible()
    qt.processEvents()
    assert window.preview.geometry() == preview_geometry
    window.details_button.click()
    assert window.tabs.currentIndex() == 3


def test_scroll_tracking_is_optional_and_uses_the_regional_mode(control):
    window, session = control
    assert not window.motion.isChecked() and window.motion_status.text() == "Kapalı"
    window.motion.setChecked(True)
    assert session.motion and window.motion_status.text() == "Onay bekleniyor"
    window.ocr_mode.setCurrentIndex(1)
    assert not window.motion.isEnabled() and window.motion_status.text() == "Kapalı"


def test_hybrid_controls_are_independent_and_disabled_at_launch(control):
    window, session = control
    assert not window.visual.isChecked() and not window.smart_fields.isChecked()
    window.visual.setChecked(True)
    window.smart_fields.setChecked(True)
    window.visual.setChecked(False)
    assert not session.visual and session.smart_fields


def test_overlap_status_distinguishes_black_start_and_holding_previous_approval(control):
    window, session = control
    window.start_capture()
    session.view = SessionView(status="blocked")
    window.refresh()
    assert "ilk onaya kadar siyah" in window.status.text()
    assert "OCR bazı hassas verileri kaçırabilir" in window.safety_notice.text()

    session.view = SessionView(approve(SafeFrameManager(source())), status="blocked")
    window.refresh()
    assert "Son onaylı kare sabit tutuluyor" in window.status.text()
    assert window.update_rate.text() == "0 Hz · duraklatıldı"


@pytest.mark.parametrize("device,label", [("gpu", "PaddleOCR GPU"), ("rapid", "RapidOCR GPU")])
def test_selecting_gpu_or_dxcam_holds_approved_share_and_labels_cpu_mss_fallback(control, device, label):
    window, session = control
    window.start_capture()
    window.open_share()
    session.view = SessionView(approve(SafeFrameManager(source()), mask=False), status="running")
    window.refresh()
    window.ocr_engine.setCurrentIndex(window.ocr_engine.findData(device))
    assert label in window.active_ocr.text() and "hazırlanıyor" in window.active_ocr.text()
    assert pixel(window.share, window.share.width()//2, window.share.height()//2) == QColor(230, 20, 10)
    window.capture_backend.setCurrentIndex(1)
    assert "DXcam" in window.active_capture.text()
    assert pixel(window.share, window.share.width()//2, window.share.height()//2) == QColor(230, 20, 10)
    session.view = SessionView(status="running", ocr_fallback=True, capture_fallback=True)
    window.refresh()
    assert "CPU" in window.active_ocr.text() and "kullanılamadı" in window.active_ocr.text()
    assert "MSS" in window.active_capture.text() and "kullanılamadı" in window.active_capture.text()


def test_closing_while_worker_is_active_keeps_qt_responsive_and_then_exits(control, qt):
    window, session = control
    window.open_share()
    window.close()
    assert session.exits == 1 and window.isVisible() and not window.share.isVisible()
    assert "Kapatılıyor" in window.status.text()
    QTest.qWait(110)
    assert window.isVisible()
    session.alive = False
    qt.processEvents()
    window.refresh()
    assert not window.isVisible() and session.exits == 1


def test_startup_options_override_saved_profile_without_overwriting_preferences(qt, tmp_path):
    settings = QSettings(str(tmp_path / "startup.ini"), QSettings.Format.IniFormat)
    settings.setValue("protection/profile", "custom")
    saved = {"engines/capture": "mss", "analysis/regional": True, "analysis/maskInvalid": False,
             "analysis/maskPadding": 32, "analysis/targetFps": 24}
    for key, value in saved.items():
        settings.setValue(f"profiles/custom/{key}", value)
    overrides = {"analysis/regional": False, "analysis/maskInvalid": True,
                 "analysis/maskPadding": 12, "analysis/targetFps": 30}
    session = FakeSession()
    window = ControlWindow(session, [("Ekran 1", SourceChoice(1, "test"))], 0,
                           settings=settings, startup_overrides=overrides)
    try:
        assert window.ocr_mode.currentData() is False
        assert session.mask_options == (12, True)
        assert session.target_fps == 30
        window.target_fps.setValue(45)
    finally:
        session.alive = False
        window.close()

    assert settings.value("profiles/custom/analysis/regional", type=bool) is True
    assert settings.value("profiles/custom/analysis/maskInvalid", type=bool) is False
    assert settings.value("profiles/custom/analysis/maskPadding", type=int) == 32
    assert settings.value("profiles/custom/analysis/targetFps", type=int) == 45


def test_stage14_profiles_and_settings_round_trip(qt, tmp_path):
    settings = QSettings(str(tmp_path / "user.ini"), QSettings.Format.IniFormat)
    choices = [("Ekran 1", SourceChoice(1, "a"))]
    session = FakeSession()
    window = ControlWindow(session, choices, 0, settings=settings)
    try:
        assert session.choices == []
        assert window.reset_profile_button.isHidden()
        assert session.preferences == ("mss", "cpu", False, False, False, True, frozenset(Category))
        for key, flags in (("performance", (True, False, False)), ("balanced", (True, False, True)),
                           ("high", (False, True, True))):
            window.profile.setCurrentIndex(window.profile.findData(key))
            assert not window.reset_profile_button.isHidden()
            assert session.preferences == ("dxcam", "gpu", *flags, True, frozenset(Category))
        window.categories[Category.IBAN].setChecked(False)
        assert window.profile.currentData() == "high"
        window.visual_categories['private_person'].setChecked(False)
        assert 'private_person' not in session.visual_categories
        assert Category.IBAN not in session.selected_categories
        window.theme.setCurrentIndex(1)
        window.shortcut_keys.setCurrentIndex(1)
        window.preview_enabled.setChecked(False)
        window.mask_padding.setValue(20)
        window.mask_invalid.setChecked(True)
        window.target_fps.setValue(24)
        window.tabs.setCurrentIndex(1)
        window.protection_profile.setCurrentIndex(window.protection_profile.findData("balanced"))
        assert window.profile.currentData() == "balanced"
        assert 'private_person' in session.visual_categories
        assert Category.IBAN in session.selected_categories
        assert session.mask_options != (20, True)
        window.categories[Category.EMAIL].setChecked(False)
        window.profile.setCurrentIndex(window.profile.findData("high"))
        assert window.protection_profile.currentData() == "high"
        assert session.mask_options == (20, True)
        assert Category.IBAN not in session.selected_categories and Category.EMAIL in session.selected_categories
        session.alive = False
        window.close()
    finally:
        session.alive = False
        window.close()
    second = FakeSession()
    restored = ControlWindow(second, choices, 0, settings=settings)
    try:
        assert restored.theme.currentData() == "dark" and not restored.preview_enabled.isChecked()
        assert restored.shortcut_keys.currentText() == "Ctrl+Shift+F11"
        assert second.preferences == ("dxcam", "gpu", False, True, True, True, frozenset(Category) - {Category.IBAN})
        assert not restored.running and second.choices == []
        assert settings.value("profiles/high/protection/categories", "", str).split("|").count(Category.IBAN) == 0
        restored.protection_profile.setCurrentIndex(restored.protection_profile.findData("balanced"))
        assert Category.EMAIL not in second.selected_categories and Category.IBAN in second.selected_categories
        restored.profile.setCurrentIndex(restored.profile.findData("high"))
        assert 'private_person' not in second.visual_categories
        assert second.mask_options == (20, True) and second.target_fps == 24
        restored.reset_profile_button.click()
        assert Category.IBAN in second.selected_categories
        assert 'private_person' in second.visual_categories
        restored.protection_profile.setCurrentIndex(restored.protection_profile.findData("balanced"))
        assert Category.EMAIL not in second.selected_categories
        restored._restore_defaults()
        assert restored.theme.currentData() == "light" and restored.preview_enabled.isChecked()
        assert second.preferences == ("mss", "cpu", False, False, False, True, frozenset(Category))
    finally:
        second.alive = False
        restored.close()


def test_window_picker_binds_exact_selection_and_disables_region_controls(control, monkeypatch):
    window, session = control
    import gui
    from window_capture import WindowTarget

    target = WindowTarget(301, 10, 3)
    monkeypatch.setattr(gui, "list_windows", lambda: [("Brauzer", WindowTarget(302, 10, 3)),
                                                     ("Brauzer", target)])
    monkeypatch.setattr(gui.QInputDialog, "getItem", lambda _parent, _title, _label, items, *_: (items[1], True))
    window.start_capture()
    window._pick_window()
    choice = window.source.currentData()
    assert choice.window is target and session.choices[-1] == choice
    assert not window.region_button.isEnabled() and not window.capture_backend.isEnabled()
    window.source.setCurrentIndex(0)
    assert session.choices[-1].window is None and window.region_button.isEnabled()


def test_legacy_active_profile_settings_migrate_to_one_profile(qt, tmp_path):
    settings = QSettings(str(tmp_path / "legacy.ini"), QSettings.Format.IniFormat)
    settings.setValue("protection/profile", "custom")
    settings.setValue("protection/categories", Category.IBAN.value)
    settings.setValue("analysis/maskPadding", 12)
    session = FakeSession()
    window = ControlWindow(session, [("Ekran", SourceChoice(1, "a"))], 0, settings=settings)
    try:
        assert session.selected_categories == {Category.IBAN} and session.mask_options == (12, False)
        window.profile.setCurrentIndex(window.profile.findData("balanced"))
        assert session.selected_categories == set(Category)
        window.profile.setCurrentIndex(window.profile.findData("custom"))
        assert session.selected_categories == {Category.IBAN} and session.mask_options == (12, False)
    finally:
        session.alive = False
        window.close()


def test_stage14_drag_mapping_clips_letterbox_and_maps_scaled_negative_display():
    assert physical_box(QRect(-1430, 80, 230, 130), QRect(-1440, 0, 960, 540), (1920, 1080)) == (20, 160, 460, 260)
    assert physical_box(QRect(-5, 35, 20, 20), QRect(0, 40, 100, 50), (160, 80)) == (0, 0, 24, 24)
    assert physical_box(QRect(0, 0, 30, 20), QRect(0, 40, 100, 50), (160, 80)) is None


def test_stage14_manual_editor_and_preview_guard(control, qt, monkeypatch):
    window, session = control
    active = source()
    overlaps = True
    monkeypatch.setattr("gui.share_overlaps", lambda *_: overlaps)
    window.start_capture()
    first = approve(SafeFrameManager(active), mask=False)
    session.view = SessionView(first, status="running", source=active)
    window.refresh()
    assert window.preview._image.isNull()
    assert window.add_mask.isEnabled()
    overlaps = False
    window.refresh()
    assert session.preview_handle == int(window.winId()) and not window.preview._image.isNull()
    window.add_mask.click()
    assert window.hold == "paused" and window.preview.armed
    rect = window.preview.image_rect()
    p1, p2 = rect.center(), rect.center() + QPoint(24, 16)
    QTest.mousePress(window.preview, Qt.MouseButton.LeftButton, pos=p1)
    QTest.mouseMove(window.preview, p2)
    QTest.mouseRelease(window.preview, Qt.MouseButton.LeftButton, pos=p2)
    first_box, = session.manual
    assert first_box[2] > 0 and first_box[3] > 0
    assert session.view.output is None and window.share._image.isNull()
    window.add_mask.click()
    window.preview.selected.emit(QRect(rect.left() + 5, rect.top() + 5, 22, 16))
    assert len(session.manual) == 2
    window.edit_mask.click()
    window.preview.selected.emit(QRect(rect.left() + 10, rect.top() + 10, 22, 16))
    assert session.manual[0] != first_box and len(session.manual) == 2
    window.remove_mask.click()
    assert len(session.manual) == 1
    window.clear_masks.click()
    assert session.manual == ()
    window.panic_button.click()
    assert window.preview._image.isNull() and window.share._image.isNull()
    window.source.setCurrentIndex(1)
    assert window.hold == "panic" and window.start_button.text() == "Devam et"
    window.start_button.click()
    assert window.hold is None


def test_stage14_automatic_and_manual_masks_remain_independent():
    active = source()
    manager = SafeFrameManager(active, MaskPolicy(padding=0))
    manager.manual_masks = ((4, 4, 16, 10), (130, 60, 20, 10))
    combined = approve(manager)
    assert combined.metrics.mask_count == 3
    assert not combined.image[4:14, 4:20].any() and not combined.image[60:70, 130:150].any()
    assert not combined.image[20:60, 40:120].any()
    manager.manual_masks = ()
    without_manual = approve(manager, frame_id=2)
    assert without_manual.image[4:14, 4:20].any() and not without_manual.image[20:60, 40:120].any()
    without_passwords = approve(SafeFrameManager(active, MaskPolicy(categories=frozenset(Category) - {Category.PASSWORD})))
    assert without_passwords.metrics.mask_count == 0 and without_passwords.image[20:60, 40:120].any()


def test_stage14_new_manual_mask_preserves_prior_automatic_coverage_on_ocr_miss():
    active = source()
    manager = SafeFrameManager(active, MaskPolicy(padding=0))
    approve(manager)
    manager.manual_masks = ((4, 4, 16, 10),)
    manager.restart(manager.approved, visible=False)
    waiting = manager.output()
    assert waiting.frame_id is None and not waiting.image.any()
    after_miss = approve(manager, frame_id=2, mask=False)
    assert not after_miss.image[4:14, 4:20].any()
    assert not after_miss.image[20:60, 40:120].any()
    assert after_miss.metrics.mask_count == 2


def test_stage14_synthetic_preview_renders_both_themes(qt, monkeypatch):
    directory = os.getenv("SSG_STAGE14_SCREENSHOTS")
    monkeypatch.setattr("gui.share_overlaps", lambda *_: False)
    active = source(size=(840, 440))
    canvas = QImage(840, 440, QImage.Format.Format_BGR888)
    canvas.fill(QColor("#e9eff8"))
    painter = QPainter(canvas)
    painter.setPen(QColor("#253653"))
    painter.setFont(QFont("Segoe UI", 22, QFont.Weight.Bold))
    painter.drawText(36, 57, "Sentetik paylaşım")
    painter.setFont(QFont("Segoe UI", 12))
    painter.drawText(38, 90, "Demo hesap bilgileri")
    painter.fillRect(36, 123, 768, 250, QColor("#ffffff"))
    painter.fillRect(72, 167, 92, 92, QColor("#365bc4"))
    painter.setPen(QColor("#ffffff"))
    painter.setFont(QFont("Segoe UI", 28, QFont.Weight.Bold))
    painter.drawText(QRect(72, 167, 92, 92), Qt.AlignmentFlag.AlignCenter, "SD")
    painter.setPen(QColor("#253653"))
    painter.setFont(QFont("Segoe UI", 15))
    painter.drawText(196, 204, "Sentetik Demo")
    email = "E-posta: demo@example.test"
    text_width = painter.fontMetrics().horizontalAdvance(email)
    painter.drawText(196, 247, email)
    painter.drawText(72, 323, "Durum: Hazır")
    painter.end()
    raw = np.frombuffer(canvas.bits(), np.uint8).reshape(440, canvas.bytesPerLine())[:, :840*3]
    raw = raw.reshape(440, 840, 3).copy()
    manager = SafeFrameManager(active, MaskPolicy(padding=0))
    manager.manual_masks = ((68, 163, 102, 102),)
    assert manager.queue(1, perf_counter())
    assert manager.begin(1)
    assert manager.complete(Scan(1, raw, False, OcrResult(
        (block(email, (194, 220, text_width + 5, 34)),), input_sizes=(active.size,)), None))
    assert manager.output().metrics.mask_count == 2

    session = FakeSession()
    window = ControlWindow(session, [("Ekran 1 · Demo · 840 × 440", SourceChoice(1, "a"))], 0)
    try:
        window.show()
        window.start_capture()
        session.view = SessionView(manager.output(), 30, "running", source=active, approved_fps=2.0)
        window.refresh()
        window._manual = manager.manual_masks
        window._update_mask_list()
        qt.processEvents()
        assert window.preview.isVisible() and not window.preview._image.isNull()
        if directory:
            target = Path(directory)
            assert window.tabs.widget(0).horizontalScrollBar().maximum() == 0
            assert window.grab().save(str(target / "arayuz_acik.png"))
            window.theme.setCurrentIndex(1)
            qt.processEvents()
            assert window.grab().save(str(target / "arayuz_koyu.png"))
            assert window.preview.grab().save(str(target / "manuel_ve_otomatik_maske.png"))
            window.tabs.setCurrentIndex(1)
            qt.processEvents()
            assert window.grab().save(str(target / "koruma.png"))
    finally:
        session.alive = False
        window.close()


@pytest.mark.parametrize("backend", ["wgc", "dxcam"])
def test_event_driven_capture_labels_idle_and_shows_fps_on_new_frames(control, backend):
    window, session = control
    session.view = SessionView(status="running", capture_backend=backend, capture_fps=0)
    window.refresh()
    assert window.summary_values["capture"].text() == window.capture_fps.text() == "Görüntü sabit"
    session.view = replace(session.view, capture_fps=24.5)
    window.refresh()
    assert window.capture_fps.text() == "24.5 FPS"
    session.view = replace(session.view, status="paused", capture_fps=0)
    window.refresh()
    assert window.summary_values["capture"].text() != "Görüntü sabit"


def test_clicking_preview_mask_names_its_origin_without_exposing_text(control, qt):
    window, session = control
    active = replace(source(), window=True)
    output = approve(SafeFrameManager(active))
    window.show()
    window.start_capture()
    session.view = SessionView(output, status="running", source=active)
    window.refresh()
    qt.processEvents()
    canvas = window.preview.image_rect()
    width, height = active.size
    x, y, w, h = output.masks[0].bounds
    point = QPoint(canvas.x() + round((x + w/2) * canvas.width() / width),
                   canvas.y() + round((y + h/2) * canvas.height() / height))
    QTest.mouseClick(window.preview, Qt.MouseButton.LeftButton, pos=point)
    assert "OCR" in window.preview_note.text()
    assert "@" not in window.preview_note.text()
    window.stop_capture()
    assert "OCR" not in window.preview_note.text()
