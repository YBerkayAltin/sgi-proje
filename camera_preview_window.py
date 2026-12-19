"""Opt-in experimental Phase 4 webcam control tab and separate presentation window.

Safety invariants:
- No camera hardware is opened and no model is loaded until the user explicitly presses Start.
- Raw camera frames NEVER enter either surface:
  - `CameraPresentationWindow` accepts ONLY verified `PROTECTED` or `OPAQUE_SAFE` frames
    (`is_silhouette=True` is strictly rejected and forces opaque black).
  - `CameraControlPreview` accepts `PROTECTED`, `OPAQUE_SAFE`, or 100% synthetic zero-raw-pixel
    local enrollment silhouettes.
- Panic, stop, privacy changes, target reset, target loss, overlap, stale frames, and errors
  synchronously force both surfaces opaque and raise `min_generation` so late results cannot paint.
- Completely independent from existing screen sharing (`ShareWindow` / `CaptureSession`).
"""
from __future__ import annotations

from importlib import invalidate_caches
from importlib.util import find_spec
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PySide6.QtCore import QProcess, QRect, QSignalBlocker, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QImage, QKeyEvent, QPaintEvent, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from camera_privacy import CameraFrameState
from camera_session import (
    CAMERA_PREVIEW_SIZE,
    CameraDisplayFrame,
    CameraPersonCandidate,
    CameraPrivacyWorker,
    CameraSessionView,
)
from camera_virtual_output import CameraVirtualOutput, VirtualCameraView
from gui_tools import physical_box


CAMERA_PRESENTATION_TITLE = "SensitiveScreenGuard - Kamera Önizleme"

CAMERA_STATUS_LABELS: dict[str, str] = {
    "stopped": "Kapalı · Kamera aygıtı açılmadı",
    "starting": "Başlatılıyor · CUDA YOLOE ve kamera hazırlanıyor",
    "running": "Aktif",
    "panic": "Acil karartma aktif · Çıktı opak",
    "error": "Başlatılamadı veya akış durdu",
}

CAMERA_REASON_LABELS: dict[str, str] = {
    "ok": "Kişi takip ediliyor",
    "stopped": "Kapalı",
    "starting": "Hazırlanıyor",
    "panic": "Acil karartma",
    "target_uninitialized": "Hedef seçilmedi · Paylaşım opak",
    "target_selecting": "Hedef doğrulanıyor · Opak",
    "target_reset": "Hedef sıfırlandı · Opak",
    "privacy_changed": "Gizlilik ayarı değişti · Opak",
    "stale_frame": "Gecikmiş kare reddedildi · Opak",
    "bystander_overlap": "İkinci kişi çakışması · Opak güvenli",
    "identity_hold": "Kişiler geçici olarak maskelendi, arka plan görünür",
    "multiple_faces_on_target": "Hedefte birden fazla yüz · Opak güvenli",
    "yolo_person_unconfirmed": "Hedef kişi doğrulanamadı · Opak güvenli",
    "track_lost": "Takip kaybedildi · Opak güvenli",
    "track_ambiguous": "Takip belirsiz veya ani değişim · Opak güvenli",
    "track_failed": "Takip başarısız · Opak güvenli",
    "track_uninitialized": "Hedef seçilmedi · Opak güvenli",
    "tracker_lost": "Takip kaybedildi · Opak güvenli",
    "tracker_ambiguous": "Takip belirsiz veya ani değişim · Opak güvenli",
    "tracker_error": "Takip hatası · Opak güvenli",
    "yolo_error": "YOLOE hatası · Opak güvenli",
    "cuda_unavailable": "CUDA kullanılamıyor",
    "device_open_error": "Kamera aygıtı açılamadı",
    "capture_error": "Kamera okuma hatası",
}


class CameraSafeSurface(QWidget):
    """Fail-closed Qt surface accepting ONLY sealed `CameraDisplayFrame` outputs."""

    def __init__(self, *, allow_silhouette: bool = False) -> None:
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self._allow_silhouette = bool(allow_silhouette)
        self._image = QImage()
        self._min_generation = 0
        self._last_generation = -1
        self._last_published_at = float("-inf")
        self.last_presented_generation = 0
        self.last_presented_frame_id: int | None = None
        self.last_presented_is_opaque = True
        self.painted_at: float | None = None

    def force_opaque(self, min_generation: int | None = None) -> None:
        """Synchronously blank the surface to opaque black and reject older generations."""
        changed = not self._image.isNull()
        if min_generation is not None and min_generation > self._min_generation:
            self._min_generation = int(min_generation)
            changed = True
        self._last_published_at = float("-inf")
        self._last_generation = max(self._last_generation, self._min_generation)
        self.last_presented_generation = self._min_generation
        self.last_presented_frame_id = None
        self.last_presented_is_opaque = True
        self.painted_at = None
        if not self._image.isNull():
            self._image = QImage()
        if changed:
            self.repaint()

    def present(self, frame: CameraDisplayFrame | None) -> bool:
        if frame is not None and not isinstance(frame, CameraDisplayFrame):
            raise TypeError("Kamera yüzeyi yalnızca CameraDisplayFrame çıktısını kabul eder.")
        if frame is None:
            self.force_opaque()
            return False

        if frame.generation < self._min_generation:
            return False

        if frame.is_silhouette and not self._allow_silhouette:
            self.force_opaque(frame.generation)
            return False

        if frame.generation == self._last_generation and frame.published_at < self._last_published_at:
            return False

        pixels = frame.image
        if (
            not isinstance(pixels, np.ndarray)
            or pixels.dtype != np.uint8
            or pixels.ndim != 3
            or pixels.shape[2] != 3
            or pixels.size == 0
            or pixels.flags.writeable
            or not pixels.flags.c_contiguous
        ):
            self.force_opaque(frame.generation)
            return False

        if frame.opaque and not frame.is_silhouette:
            self._last_generation = frame.generation
            self._last_published_at = frame.published_at
            self.last_presented_generation = frame.generation
            self.last_presented_frame_id = frame.frame_id
            self.last_presented_is_opaque = True
            self.painted_at = None
            if not self._image.isNull():
                self._image = QImage()
                self.repaint()
            return True

        if not frame.is_silhouette and (
            frame.state != CameraFrameState.PROTECTED
            or frame.frame_id is None
            or frame.captured_at is None
        ):
            self.force_opaque(frame.generation)
            return False

        if frame.generation == self._last_generation and frame.published_at == self._last_published_at and not self._image.isNull():
            return True

        height, width = pixels.shape[:2]
        self._image = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_BGR888).copy()
        self._last_generation = frame.generation
        self._last_published_at = frame.published_at
        self.last_presented_generation = frame.generation
        self.last_presented_frame_id = frame.frame_id
        self.last_presented_is_opaque = bool(frame.opaque)
        self.painted_at = None
        self.update()
        return True

    def image_rect(self) -> QRect:
        source_size = self._image.size() if not self._image.isNull() else QSize(*CAMERA_PREVIEW_SIZE)
        scaled = source_size.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect(
            (self.width() - scaled.width()) // 2,
            (self.height() - scaled.height()) // 2,
            scaled.width(),
            scaled.height(),
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if not self._image.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            painter.drawImage(self.image_rect(), self._image)
        painter.end()
        if not self._image.isNull() and self.painted_at is None and self.isVisible():
            self.painted_at = perf_counter()


class CameraPresentationWindow(CameraSafeSurface):
    """Separate native top-level presentation window for experimental webcam privacy output.

    Strictly forbids raw frames AND local enrollment silhouettes (`allow_silhouette=False`).
    """

    def __init__(self) -> None:
        super().__init__(allow_silhouette=False)
        self.setWindowTitle(CAMERA_PRESENTATION_TITLE)
        self.setMinimumSize(320, 180)
        self.resize(*CAMERA_PREVIEW_SIZE)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_F11 or (event.key() == Qt.Key.Key_Escape and self.isFullScreen()):
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        else:
            super().keyPressEvent(event)


class CameraControlPreview(CameraSafeSurface):
    """Local control preview supporting synthetic zero-raw-pixel silhouette click-to-select."""

    point_clicked = Signal(int, int)

    def __init__(self) -> None:
        super().__init__(allow_silhouette=True)
        self.setMinimumHeight(210)
        self.setAccessibleName("Güvenli kamera kontrol önizlemesi")

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._image.isNull():
            return
        pos = event.position().toPoint()
        mapped = physical_box(
            QRect(pos.x(), pos.y(), 1, 1),
            self.image_rect(),
            (self._image.width(), self._image.height()),
        )
        if mapped is not None:
            self.point_clicked.emit(mapped[0], mapped[1])


def _label(text: str, role: str) -> QLabel:
    widget = QLabel(text)
    widget.setObjectName(role)
    widget.setWordWrap(True)
    return widget


class CameraControlTab(QWidget):
    """Opt-in experimental webcam control panel integrated into ControlWindow without
    affecting existing screen sharing behavior.
    """

    def __init__(
        self,
        *,
        worker: CameraPrivacyWorker | None = None,
        virtual_output: CameraVirtualOutput | None = None,
    ) -> None:
        super().__init__()
        self.worker = worker or CameraPrivacyWorker(keep_room_visible=True)
        self.virtual_output = virtual_output or CameraVirtualOutput(
            size=self.worker.size,
            target_fps=self.worker.target_fps,
        )
        self.presentation = CameraPresentationWindow()
        self._closing = False
        self._last_candidates_key: tuple[tuple[int, tuple[int, int, int, int], int], ...] = ()

        self.device_index = QSpinBox()
        self.device_index.setRange(0, 8)
        self.device_index.setValue(0)
        self.device_index.setPrefix("#")
        self.device_index.setAccessibleName("Kamera aygıt numarası")
        self.device_index.valueChanged.connect(self._device_changed)

        self.start_button = QPushButton("Başlat")
        self.start_button.setObjectName("primary")
        self.start_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.start_button.clicked.connect(self.start_camera)

        self.stop_button = QPushButton("Durdur")
        self.stop_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop))
        self.stop_button.clicked.connect(self.stop_camera)

        self.panic_button = QPushButton("Acil karart")
        self.panic_button.setObjectName("panic")
        self.panic_button.clicked.connect(self.panic)

        self.presentation_button = QPushButton("Önizleme penceresini aç")
        self.presentation_button.clicked.connect(self.toggle_presentation)

        self.candidate_combo = QComboBox()
        self.candidate_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.candidate_combo.setMinimumContentsLength(6)
        self.candidate_combo.setAccessibleName("Kişi seçim listesi")
        self.candidate_combo.addItem("Kişi adayı bekleniyor", None)

        self.select_button = QPushButton("Hedefi seç")
        self.select_button.clicked.connect(self.select_selected_candidate)

        self.reset_target_button = QPushButton("Hedefi sıfırla")
        self.reset_target_button.clicked.connect(self.reset_target)

        initial_view = self.worker.snapshot()

        self.censor_mode_combo = QComboBox()
        self.censor_mode_combo.setAccessibleName("Kamera gizleme modu")
        self.censor_mode_combo.addItem("Yalnızca seçili kişiyi göster", True)
        self.censor_mode_combo.addItem("Sadece diğer kişileri gizle", False)
        mode_idx = self.censor_mode_combo.findData(initial_view.mask_background)
        self.censor_mode_combo.setCurrentIndex(max(0, mode_idx))
        self.censor_mode_combo.currentIndexChanged.connect(self._privacy_options_changed)

        self.censor_style_combo = QComboBox()
        self.censor_style_combo.setAccessibleName("Kamera sansür stili")
        self.censor_style_combo.addItem("Görünmezlik", "invisible")
        self.censor_style_combo.addItem("Bulanıklaştır", "blur")
        self.censor_style_combo.addItem("Pikselleştir", "pixelate")
        self.censor_style_combo.addItem("Siyah", "solid")
        style_idx = self.censor_style_combo.findData(initial_view.censor_style)
        self.censor_style_combo.setCurrentIndex(max(0, style_idx))
        self.censor_style_combo.currentIndexChanged.connect(self._privacy_options_changed)

        self.reset_bg_button = QPushButton("Arka planı sıfırla")
        self.reset_bg_button.setToolTip("Görünmezlik modunda öğrenilen temiz oda arka planını sıfırlar.")
        self.reset_bg_button.clicked.connect(self._reset_clean_plate)

        self.virtual_camera_toggle = QCheckBox("Sanal kamera")
        self.virtual_camera_toggle.setChecked(False)
        self.virtual_camera_toggle.setAccessibleName("İsteğe bağlı sanal kamera çıkışı")
        self.virtual_camera_toggle.toggled.connect(self._virtual_camera_toggled)
        self.virtual_camera_setup = QPushButton("Kurulum")
        self.virtual_camera_setup.setAccessibleName("Sanal kamera kurulumu")
        self.virtual_camera_setup.clicked.connect(self._show_virtual_camera_setup)
        self._installer = QProcess(self)
        self._installer.finished.connect(self._virtual_camera_install_finished)
        self._installer.errorOccurred.connect(self._virtual_camera_install_error)
        self._install_message = ""
        self.virtual_camera_status = _label("", "muted")
        self.virtual_camera_error = _label("", "analysisNotice")
        self.virtual_camera_error.setVisible(False)

        self.status_label = _label("", "status")
        self.error_notice = _label("", "analysisNotice")
        self.error_notice.setVisible(False)

        self.control_preview = CameraControlPreview()
        self.control_preview.point_clicked.connect(self._preview_clicked)
        overlay = QVBoxLayout(self.control_preview)
        overlay.addStretch()
        self.preview_empty = _label("Kamera kapalı", "emptyPreview")
        self.preview_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        overlay.addWidget(self.preview_empty)
        overlay.addStretch()

        self.preview_note = _label("Listeden kişiyi seçin veya silüetine tıklayın.", "muted")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(9)
        title_row = QHBoxLayout()
        title_row.addWidget(_label("Kamera önizleme", "pageTitle"), 1)
        title_row.addWidget(self.presentation_button)
        root.addLayout(title_row)

        controls_row = QHBoxLayout()
        controls_row.setSpacing(8)
        controls_row.addWidget(QLabel("Aygıt"))
        controls_row.addWidget(self.device_index)
        controls_row.addWidget(self.start_button)
        controls_row.addWidget(self.stop_button)
        controls_row.addWidget(self.panic_button)
        controls_row.addStretch()
        root.addLayout(controls_row)

        selection_row = QHBoxLayout()
        selection_row.setSpacing(8)
        selection_row.addWidget(QLabel("Hedef kişi"))
        selection_row.addWidget(self.candidate_combo, 1)
        selection_row.addWidget(self.select_button)
        selection_row.addWidget(self.reset_target_button)
        root.addLayout(selection_row)

        privacy_row = QHBoxLayout()
        privacy_row.setSpacing(8)
        privacy_row.addWidget(QLabel("Gizleme modu"))
        privacy_row.addWidget(self.censor_mode_combo, 1)
        root.addLayout(privacy_row)
        style_row = QHBoxLayout()
        style_row.addWidget(QLabel("Sansür stili"))
        style_row.addWidget(self.censor_style_combo, 1)
        style_row.addWidget(self.reset_bg_button)
        root.addLayout(style_row)

        virtual_row = QHBoxLayout()
        virtual_row.setSpacing(8)
        virtual_row.addWidget(self.virtual_camera_toggle)
        virtual_row.addWidget(self.virtual_camera_setup)
        virtual_row.addWidget(self.virtual_camera_status, 1)
        root.addLayout(virtual_row)
        root.addWidget(self.virtual_camera_error)

        card = QFrame()
        card.setObjectName("monitor")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 9, 12, 9)
        card_layout.setSpacing(6)
        card_layout.addWidget(self.status_label)
        card_layout.addWidget(self.error_notice)
        card_layout.addWidget(self.control_preview, 1)
        card_layout.addWidget(self.preview_note)
        root.addWidget(card, 1)

        self.refresh()

    def _force_surfaces_opaque(self, generation: int, *, reason: str = "forced_black") -> None:
        self.presentation.force_opaque(generation)
        self.control_preview.force_opaque(generation)
        self.virtual_output.force_black(min_generation=generation, reason=reason)

    def _sync_virtual_output(self, view: CameraSessionView) -> None:
        if not self.virtual_output.is_active():
            return
        if view.status in ("stopped", "panic", "error"):
            self.virtual_output.force_black(min_generation=view.generation, reason=view.status)
            return
        # Strictly forward ONLY the separate presentation/sharing channel CameraDisplayFrame.
        self.virtual_output.submit(view.presentation)

    def set_virtual_camera_enabled(self, enabled: bool) -> VirtualCameraView:
        if self._closing:
            return self.virtual_output.snapshot()
        self._install_message = ""
        if enabled:
            view = self.worker.snapshot()
            vo = self.virtual_output.start(
                min_generation=view.generation,
                after_frame_id=view.presentation.frame_id,
            )
        else:
            vo = self.virtual_output.stop(reason="stopped")
        with QSignalBlocker(self.virtual_camera_toggle):
            self.virtual_camera_toggle.setChecked(vo.enabled)
        self.refresh()
        return vo

    def _show_virtual_camera_setup(self) -> None:
        if self._closing:
            return
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Sanal kamera kurulumu")
        dialog.setText(
            "Sanal kamera için OBS Studio ve SGI’nin Python paketi gerekir. "
            "Kurulumdan sonra Sanal kamera kutusunu açın."
        )
        download = dialog.addButton("OBS Studio’yu indir", QMessageBox.ButtonRole.ActionRole)
        install = dialog.addButton("Paketi kur", QMessageBox.ButtonRole.ActionRole)
        install.setEnabled(find_spec("pyvirtualcam") is None)
        dialog.addButton(QMessageBox.StandardButton.Close)
        dialog.exec()
        if dialog.clickedButton() is download:
            QDesktopServices.openUrl(QUrl("https://obsproject.com/download"))
        elif dialog.clickedButton() is install and not self._closing:
            python = Path(sys.executable)
            if python.name.lower() == "pythonw.exe":
                python = python.with_name("python.exe")
            self._install_message = "Paket kuruluyor…"
            self._installer.start(str(python), ["-m", "pip", "install", "pyvirtualcam"])
            self.refresh()

    def _virtual_camera_install_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        invalidate_caches()
        self._install_message = (
            "Paket hazır. OBS Studio kuruluysa sanal kamerayı açabilirsiniz."
            if code == 0 and status == QProcess.ExitStatus.NormalExit
            else "Paket kurulamadı. İnternet bağlantısını kontrol edip yeniden deneyin."
        )
        if not self._closing:
            self.refresh()

    def _virtual_camera_install_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._install_message = "Kurulum başlatılamadı."
            if not self._closing:
                self.refresh()

    def _virtual_camera_toggled(self, enabled: bool) -> None:
        if self._closing:
            return
        self.set_virtual_camera_enabled(bool(enabled))

    def start_camera(self) -> None:
        if self._closing:
            return
        view = self.worker.start(self.device_index.value())
        self._force_surfaces_opaque(view.generation, reason="starting")
        self.refresh()

    def stop_camera(self) -> None:
        view = self.worker.stop()
        self._force_surfaces_opaque(view.generation, reason="stopped")
        self.refresh()

    def panic(self) -> None:
        view = self.worker.panic()
        self._force_surfaces_opaque(view.generation, reason="panic")
        self.refresh()

    def reset_target(self) -> None:
        view = self.worker.reset_target()
        self._force_surfaces_opaque(view.generation, reason="target_reset")
        self.refresh()

    def _device_changed(self, value: int) -> None:
        if self._closing:
            return
        view = self.worker.set_device_index(int(value))
        self._force_surfaces_opaque(view.generation, reason="device_changed")
        self.refresh()

    def _privacy_options_changed(self, *_args) -> None:
        if self._closing:
            return
        mask_bg = bool(self.censor_mode_combo.currentData())
        style = self.censor_style_combo.currentData()
        sender = self.sender()
        if sender is self.censor_mode_combo and not mask_bg and style == "solid":
            style = "invisible"
        elif sender is self.censor_mode_combo and mask_bg and style == "invisible":
            style = "solid"
        elif sender is self.censor_style_combo and style == "invisible" and mask_bg:
            mask_bg = False
        view = self.worker.set_privacy_options(mask_background=mask_bg, style=style)
        with QSignalBlocker(self.censor_mode_combo), QSignalBlocker(self.censor_style_combo):
            m_idx = self.censor_mode_combo.findData(view.mask_background)
            if m_idx >= 0:
                self.censor_mode_combo.setCurrentIndex(m_idx)
            s_idx = self.censor_style_combo.findData(view.censor_style)
            if s_idx >= 0:
                self.censor_style_combo.setCurrentIndex(s_idx)
        self._force_surfaces_opaque(view.generation, reason="privacy_changed")
        self.refresh()

    def _reset_clean_plate(self) -> None:
        if self._closing:
            return
        self.worker.reset_clean_plate()
        self.refresh()

    def select_selected_candidate(self) -> None:
        if self._closing:
            return
        candidate_id = self.candidate_combo.currentData()
        if candidate_id is None:
            return
        view = self.worker.select_candidate(int(candidate_id))
        if view is not None:
            self._force_surfaces_opaque(view.generation, reason="target_selecting")
        self.refresh()

    def _preview_clicked(self, x: int, y: int) -> None:
        if self._closing:
            return
        snap = self.worker.snapshot()
        if snap.status != "running" or snap.target_selected or not snap.candidates:
            return
        view = self.worker.select_candidate_at(x, y)
        if view is not None:
            self._force_surfaces_opaque(view.generation, reason="target_selecting")
            self.refresh()

    def open_presentation(self) -> None:
        if self._closing:
            return
        if not self.presentation.isVisible() and not self.presentation.isFullScreen():
            area = self.screen().availableGeometry()
            size = self.presentation.size().scaled(area.size() - QSize(32, 64), Qt.AspectRatioMode.KeepAspectRatio)
            self.presentation.resize(self.presentation.size().boundedTo(size))
            self.presentation.move(area.center() - self.presentation.rect().center())
        self.presentation.show()
        self.presentation.raise_()
        self.present_latest()
        self.refresh()

    def toggle_presentation(self) -> None:
        if self.presentation.isVisible() and not self.presentation.isMinimized():
            self.presentation.close()
        else:
            if self.presentation.isMinimized():
                self.presentation.showNormal()
            self.open_presentation()
        self.refresh()

    def present_latest(self) -> None:
        if self._closing:
            return
        view = self.worker.snapshot()
        if view.status in ("stopped", "panic", "error"):
            if not self.presentation._image.isNull():
                self.presentation.force_opaque(view.generation)
            if not self.control_preview._image.isNull():
                self.control_preview.force_opaque(view.generation)
            self._sync_virtual_output(view)
            return
        if self.presentation.isVisible() and not self.presentation.isMinimized():
            self.presentation.present(view.presentation)
        if self.control_preview.isVisible():
            self.control_preview.present(view.control_preview)
        self._sync_virtual_output(view)

    def _sync_candidates(self, candidates: tuple[CameraPersonCandidate, ...]) -> None:
        key = tuple((c.candidate_id, c.bounds, c.generation) for c in candidates)
        if key == self._last_candidates_key:
            return
        self._last_candidates_key = key
        previous = self.candidate_combo.currentData()
        with QSignalBlocker(self.candidate_combo):
            self.candidate_combo.clear()
            if not candidates:
                self.candidate_combo.addItem("Kişi adayı bekleniyor", None)
            else:
                for cand in candidates:
                    self.candidate_combo.addItem(f"Kişi {cand.candidate_id}", cand.candidate_id)
                idx = self.candidate_combo.findData(previous)
                if idx >= 0:
                    self.candidate_combo.setCurrentIndex(idx)

    def refresh(self) -> None:
        view: CameraSessionView = self.worker.snapshot()
        if view.status in ("stopped", "panic", "error"):
            self.presentation.force_opaque(view.generation)
            self.control_preview.force_opaque(view.generation)
        else:
            self.presentation.present(view.presentation)
            self.control_preview.present(view.control_preview)
        self._sync_virtual_output(view)

        self._sync_candidates(view.candidates)

        vo = self.virtual_output.snapshot()
        if self.virtual_camera_toggle.isChecked() != vo.enabled:
            with QSignalBlocker(self.virtual_camera_toggle):
                self.virtual_camera_toggle.setChecked(vo.enabled)
        if vo.enabled:
            self.virtual_camera_status.setText("Açık · Karartıldı" if vo.showing_black else "Açık")
        else:
            self.virtual_camera_status.setText(self._install_message or "Kapalı")
        self.virtual_camera_error.setVisible(bool(vo.last_error) and not self._install_message)
        self.virtual_camera_error.setText(vo.last_error or "")

        pres_visible = self.presentation.isVisible() and not self.presentation.isMinimized()
        self.presentation_button.setText(
            "Önizleme penceresini kapat" if pres_visible else "Önizleme penceresini aç"
        )

        base_status = CAMERA_STATUS_LABELS.get(view.status, view.status)
        reason_text = CAMERA_REASON_LABELS.get(view.presentation.reason, view.presentation.reason)
        if view.status == "running":
            self.status_label.setText(f"{base_status} · {reason_text}")
        else:
            self.status_label.setText(base_status)

        has_error = bool(view.last_error)
        self.error_notice.setVisible(has_error)
        self.error_notice.setText(view.last_error or "")

        showing_image = not self.control_preview._image.isNull()
        self.preview_empty.setVisible(not showing_image)
        if view.status == "stopped":
            self.preview_empty.setText("Kamera kapalı")
        elif view.status == "panic":
            self.preview_empty.setText("Acil karartma açık")
        elif view.status == "error":
            self.preview_empty.setText("Kamera hatası")
        elif view.status == "starting":
            self.preview_empty.setText("Kamera hazırlanıyor…")
        else:
            self.preview_empty.setText("Görüntü karartıldı")

        self.preview_note.setVisible(view.control_preview.is_silhouette)

        active = view.status in ("starting", "running")
        self.start_button.setEnabled(not active and not self._closing)
        self.stop_button.setEnabled(active and not self._closing)
        self.panic_button.setEnabled(not self._closing)
        self.select_button.setEnabled(
            view.status == "running" and not view.target_selected and bool(view.candidates) and not self._closing
        )
        self.reset_target_button.setEnabled(
            view.status == "running" and view.target_selected and not self._closing
        )
        self.candidate_combo.setEnabled(
            view.status == "running" and not view.target_selected and bool(view.candidates) and not self._closing
        )
        self.censor_mode_combo.setEnabled(not self._closing)
        self.censor_style_combo.setEnabled(not self._closing)
        self.reset_bg_button.setEnabled(not self._closing and not view.mask_background)
        self.device_index.setEnabled(not self._closing)
        installing = self._installer.state() != QProcess.ProcessState.NotRunning
        self.virtual_camera_toggle.setEnabled(not self._closing and not installing)
        self.virtual_camera_setup.setEnabled(not self._closing and not installing and not vo.enabled)

    def shutdown(self) -> None:
        self._closing = True
        view = self.worker.stop()
        self._force_surfaces_opaque(view.generation, reason="shutdown")
        self.virtual_output.close()
        self.presentation.close()
        for control in (
            self.device_index,
            self.start_button,
            self.stop_button,
            self.panic_button,
            self.presentation_button,
            self.candidate_combo,
            self.select_button,
            self.reset_target_button,
            self.censor_mode_combo,
            self.censor_style_combo,
            self.reset_bg_button,
            self.virtual_camera_toggle,
            self.virtual_camera_setup,
        ):
            control.setEnabled(False)

    def is_alive(self) -> bool:
        return self.worker.is_alive()
