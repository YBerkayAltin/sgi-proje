from argparse import Namespace
from datetime import datetime, timedelta
from importlib.util import find_spec
import os
from pathlib import Path
import sys
from time import perf_counter

from mss import MSS, ScreenShotError
from PySide6.QtCore import QEvent, QSettings, QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QCloseEvent, QIcon, QPainter
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFormLayout, QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLabel,
                               QMessageBox, QPushButton, QScrollArea, QSpinBox, QStackedWidget, QStyle, QVBoxLayout, QWidget)

from camera_preview_window import CameraControlTab
from camera_session import CameraPrivacyWorker
from capture import select_monitor
from capture_session import CaptureSession, SourceChoice, resolve_source, share_overlaps
from config import DEFAULTS, SENSITIVE_DEFAULTS, AppConfig, OcrConfig
from gui_style import CATEGORY_LABELS, PROFILES, control_style
from gui_tools import PANIC_KEYS, PANIC_KEY_CHOICES, MaskPreview, PanicShortcut, RegionPicker, physical_box, qt_screen
from masking import DEFAULT_MASKED_STATUSES, MaskPolicy
from ocr_worker import gpu_python, rapid_python
from regional import RegionalConfig
from safe_frame import FrameState
from sensitive_rules import Category, Status
from share_window import ShareWindow
from idle_preview import IdlePreviewGrabber
from window_capture import list_windows
import visual_yolo

CONTROL_TITLE = "Screen Guard - Kontrol"

YOLO_LABELS = {
    "qr_code": "QR kod",
    "face": "Yüz",
    "id_card": "Kimlik kartı",
    "credit_card": "Kredi ve banka kartı",
}
MASK_ORIGINS = {
    "guarded": "Geçici koruma", "retained": "Önceki kare koruması",
    "yolo_model": "YOLOE görsel koruma",
    "input_field": "Akıllı giriş alanı", "proactive": "Proaktif kalkan",
    "ocr_or_cache": "OCR", "manual": "Manuel maske",
}


def _yolo_prerequisite_warning() -> str | None:
    if not visual_yolo.YOLO_MODEL.is_file():
        return ("Yerel YOLOE modeli bulunamadı (.ocr-models/yolo/yoloe_privacy_seg.onnx). "
                "YOLOE açıkken kareler güvenlik gereği yayınlanmaz.")
    if os.name == "nt":
        if rapid_python() is None and find_spec("onnxruntime") is None:
            return ("YOLOE için gerekli ONNX Runtime ortamı (.venv-rapid) bulunamadı. "
                    "YOLOE açıkken kareler güvenlik gereği yayınlanmaz.")
        torch_lib = Path(sys.prefix) / "Lib/site-packages/torch/lib"
        has_torch_cuda = torch_lib.is_dir() and all((torch_lib / name).is_file() for name in visual_yolo.CUDA_DLLS)
        if gpu_python() is None and not has_torch_cuda:
            return ("YOLOE için gerekli GPU/CUDA ortamı (.venv-gpu) bulunamadı. "
                    "YOLOE açıkken kareler güvenlik gereği yayınlanmaz.")
    return None

STATES = {
    FrameState.WAITING: "İlk analiz bekleniyor",
    FrameState.ANALYZING: "OCR devam ediyor",
    FrameState.PROCESSED: "Paylaşılabilir görüntü aktif",
    FrameState.FAILED: "Analiz başarısız",
    FrameState.STALE: "Yeni kaynak veya geçersiz kare",
}

STATUS = {
    "stopped": "Hazır",
    "starting": "Kaynak hazırlanıyor",
    "preparing": "Modeller hazırlanıyor",
    "idle_preparing": "Modeller arka planda hazırlanıyor · Yakalama kapalı",
    "blocked": "Yakalama alanında paylaşım veya önizleme penceresi var. Pencereyi taşıyın veya bölge seçin.",
    "paused": "Duraklatıldı",
    "panic": "Acil karartma aktif",
    "source": "Seçilen ekran veya bölge kullanılamıyor",
    "capture": "Ekran yakalanamadı",
    "window_lost": "Seçilen pencere kapandı. Yeni bir pencere seçin.",
    "window_hidden": "Seçilen pencere gizli veya küçültüldü. Pencereyi geri yükleyin.",
    "window_resize_mask": "Pencere boyutu değişti. Eski boyutu geri yükleyin veya manuel maskeleri temizleyip yeniden ekleyin.",
    "window_capture": "Seçilen pencerenin görüntüsü alınamıyor.",
    "window_unsupported": "Pencere yakalama desteği kullanılamıyor.",
    "failed": "Yakalama oturumu sona erdi",
}

OCR_LABELS = {"cpu": "PaddleOCR CPU", "gpu": "PaddleOCR GPU", "auto": "PaddleOCR otomatik",
              "rapid": "RapidOCR GPU (CUDA)"}


def button(text, action, role=None, icon=None):
    widget = QPushButton(text)
    if role:
        widget.setObjectName(role)
    if icon is not None:
        widget.setIcon(widget.style().standardIcon(icon))
    widget.clicked.connect(action)
    return widget


def row(*widgets):
    layout = QHBoxLayout()
    layout.setSpacing(8)
    for widget in widgets:
        layout.addWidget(widget)
    return layout


def label(text, role):
    widget = QLabel(text)
    widget.setObjectName(role)
    widget.setWordWrap(True)
    return widget


class ControlWindow(QWidget):
    def __init__(self, session: CaptureSession, choices: list[tuple[str, SourceChoice]], selected: int,
                 *, regional_enabled: bool = True, motion_enabled: bool = False, settings: QSettings | None = None,
                 mask_padding: int = SENSITIVE_DEFAULTS.padding, mask_invalid: bool = False, target_fps: int = 30,
                 initial_profile: str = "custom", startup_overrides: dict[str, int | bool] | None = None,
                 camera_worker: CameraPrivacyWorker | None = None):
        super().__init__()
        self.setObjectName("control")
        self.setWindowTitle(CONTROL_TITLE)
        self._fit_window()
        self.session = session
        self.settings = settings
        self.initial_profile = initial_profile
        self._active_profile = initial_profile
        self._profiles = {}
        self._startup_overrides = dict(startup_overrides or {})
        self.defaults = regional_enabled, motion_enabled
        self.mask_defaults = mask_padding, mask_invalid, target_fps
        self.share = ShareWindow()
        self.share.installEventFilter(self)
        self.running = False
        self.closing = False
        self.positioned = False
        self.hold = self._manual_source = self._editor_output = self._picker = None
        self._manual = ()
        self._edit_index = None
        self._preview_registered = False
        self._idle_preview = IdlePreviewGrabber()

        self.source = QComboBox()
        self.source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.source.setMinimumContentsLength(10)
        for name, choice in choices:
            self.source.addItem(name, choice)
        self.source.setCurrentIndex(selected)
        self.source.currentIndexChanged.connect(self._source_changed)
        self.source.activated.connect(self._source_activated)
        self.ocr_mode = QComboBox()
        self.ocr_mode.addItem("Bölgesel (gerektiğinde tam)", True)
        self.ocr_mode.addItem("Tam tarama", False)
        self.ocr_mode.setCurrentIndex(0 if regional_enabled else 1)
        self.ocr_mode.currentIndexChanged.connect(self._mode_changed)
        self.motion = QCheckBox("Kaydırma takibini etkinleştir")
        self.motion.setChecked(motion_enabled)
        self.motion.setEnabled(regional_enabled)
        self.motion.toggled.connect(self._motion_changed)
        self.yolo = QCheckBox("YOLOE görsel koruma (QR, yüz, kimlik, kart)")
        self.yolo.toggled.connect(self._yolo_changed)
        self.smart_fields = QCheckBox("Akıllı giriş alanı tespiti")
        self.smart_fields.toggled.connect(lambda enabled: self._toggle_analysis(self.session.set_smart_fields, enabled))
        self.uia_shield = QCheckBox("Proaktif UIA şifre ve giriş alanı kalkanı")
        self.uia_shield.toggled.connect(lambda enabled: self._toggle_analysis(self.session.set_uia_shield, enabled))
        self.notification_shield = QCheckBox("Anlık bildirim kalkanı (toast maskeleme)")
        self.notification_shield.toggled.connect(
            lambda enabled: self._toggle_analysis(self.session.set_notification_shield, enabled))
        self.ocr_engine = QComboBox()
        for device, name in OCR_LABELS.items():
            self.ocr_engine.addItem(name, device)
        self.ocr_engine.currentIndexChanged.connect(self._engine_changed)
        self.capture_backend = QComboBox()
        self.capture_backend.addItem("MSS", "mss")
        self.capture_backend.addItem("DXcam (DXGI)", "dxcam")
        self.capture_backend.addItem("Otomatik", "auto")
        self.capture_backend.currentIndexChanged.connect(self._backend_changed)
        self.start_button = button("Başlat", self.start_capture, "primary", QStyle.StandardPixmap.SP_MediaPlay)
        self.pause_button = button("Duraklat", self.pause_capture, icon=QStyle.StandardPixmap.SP_MediaPause)
        self.stop_button = button("Durdur", self.stop_capture, icon=QStyle.StandardPixmap.SP_MediaStop)
        self.panic_button = button("Acil karart", self.panic, "panic")
        self.region_button = button("Bölge seç", self._pick_region)
        self.window_button = button("Pencere seç", self._pick_window)
        self.window_button.setEnabled(find_spec("windows_capture") is not None)
        if not self.window_button.isEnabled():
            self.window_button.setToolTip("Windows pencere yakalama bileşeni kurulmalı.")
        self.share_button = button("Pencereyi aç", self._toggle_share)
        self.mask_list = QComboBox()
        self.mask_list.setAccessibleName("Manuel maskeler")
        self.mask_list.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.mask_list.setMinimumContentsLength(6)
        self.add_mask = button("Maske ekle", lambda: self._arm_mask(-1))
        self.edit_mask = button("Düzenle", lambda: self._arm_mask(self.mask_list.currentIndex()))
        self.remove_mask = button("Kaldır", self._remove_mask)
        self.clear_masks = button("Tümünü sil", lambda: self._commit_masks(()))
        self.buttons = (self.start_button, self.pause_button, self.stop_button, self.panic_button,
                        self.region_button, self.window_button, self.share_button, self.add_mask,
                        self.edit_mask, self.remove_mask, self.clear_masks)
        self.profile = QComboBox()
        self.protection_profile = QComboBox()
        for box in (self.profile, self.protection_profile):
            box.addItem("Özel", "custom")
            for key, (name, *_) in PROFILES.items():
                box.addItem(name, key)
        self.protection_profile.currentIndexChanged.connect(self.profile.setCurrentIndex)
        self.theme = QComboBox()
        self.theme.addItem("Açık", "light")
        self.theme.addItem("Koyu", "dark")
        self.preview_enabled = QCheckBox("Canlı önizlemeyi göster")
        self.preview_enabled.setChecked(True)
        self.mask_padding = QSpinBox()
        self.mask_padding.setRange(0, max(400, mask_padding, self._startup_overrides.get("analysis/maskPadding", 0)))
        self.mask_padding.setSuffix(" px")
        self.mask_padding.setValue(mask_padding)
        self.mask_invalid = QCheckBox("Doğrulama kontrolünü geçemeyen tespitleri de maskele")
        self.mask_invalid.setChecked(mask_invalid)
        self.target_fps = QSpinBox()
        self.target_fps.setRange(1, max(120, target_fps, self._startup_overrides.get("analysis/targetFps", 0)))
        self.target_fps.setValue(target_fps)
        self.preview = MaskPreview()
        self.preview.setMinimumHeight(190)
        self.preview.setAccessibleName("Onaylı kare önizlemesi")
        self.preview.setToolTip("Ayrıntılar için maskeye tıklayın.")
        empty = QVBoxLayout(self.preview)
        empty.setContentsMargins(10, 10, 10, 10)
        self.preview_warning = label("● Maskeleme kapalı", "unmaskedWarning")
        self.preview_warning.setToolTip("Korumayı başlatmak için Başlat'a basın.")
        self.preview_warning.setVisible(False)
        empty.addWidget(self.preview_warning, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        empty.addStretch()
        self.preview_empty = label("Önizleme bekleniyor", "emptyPreview")
        self.preview_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.addWidget(self.preview_empty)
        self.preview_open_button = button("Önizlemeyi aç", self._toggle_preview)
        self.preview_open_button.setVisible(False)
        empty.addWidget(self.preview_open_button, 0, Qt.AlignmentFlag.AlignCenter)
        empty.addStretch()
        self._mask_detail = ""
        self.preview_note = label("", "status")
        self.preview_note.setVisible(False)
        self.yolo_categories = {key: QCheckBox(name) for key, name in YOLO_LABELS.items()}
        for check in self.yolo_categories.values():
            check.setChecked(True)
            check.toggled.connect(self._yolo_categories_changed)
        self.yolo_note = label("", "muted")
        self.categories = {key: QCheckBox(name) for key, name in CATEGORY_LABELS.items()}
        for check in self.categories.values():
            check.setChecked(True)
            check.toggled.connect(self._category_changed)

        self.status = label("", "status")
        self.ocr_time = QLabel()
        self.context_ocr_time = QLabel()
        self.capture_fps = QLabel()
        self.update_rate = QLabel()
        self.image_age = QLabel()
        self.approval_age = QLabel()
        self.display_latency = QLabel()
        self.capture_status = QLabel()
        self.active_capture = QLabel()
        self.active_ocr = QLabel()
        self.model_status = QLabel()
        self.gpu_name = QLabel()
        self.distinct_fps = QLabel()
        self.approved_fps = QLabel()
        self.yolo_time = QLabel()
        self.last_approved = QLabel()
        self.finding_count = QLabel()
        self.guarded_count = QLabel()
        self.motion_status = QLabel()
        self.last_error = QLabel()
        source_label = QLabel("Kaynak")
        source_label.setBuddy(self.source)
        source_row = QFormLayout()
        source_row.addRow("OCR modu", self.ocr_mode)
        source_row.addRow(self.motion)
        source_row.addRow("OCR aygıtı", self.ocr_engine)
        source_row.addRow("Yakalama yöntemi", self.capture_backend)
        source_row.addRow("MSS hedef FPS", self.target_fps)
        stats = QFormLayout()
        stats.addRow("Yakalama durumu", self.capture_status)
        stats.addRow("Etkin yakalama yöntemi", self.active_capture)
        stats.addRow("Etkin OCR aygıtı", self.active_ocr)
        stats.addRow("OCR modeli", self.model_status)
        stats.addRow("Kullanılan GPU", self.gpu_name)
        stats.addRow("Ana OCR süresi", self.ocr_time)
        stats.addRow("Ek bağlam OCR süresi", self.context_ocr_time)
        stats.addRow("YOLOE görsel koruma süresi", self.yolo_time)
        stats.addRow("Yakalama FPS", self.capture_fps)
        stats.addRow("Farklı yakalanan kare FPS", self.distinct_fps)
        stats.addRow("Farklı onaylı paylaşım FPS", self.approved_fps)
        stats.addRow("Son iki onay aralığı", self.update_rate)
        stats.addRow("Görüntü yaşı", self.image_age)
        stats.addRow("Son onaylı karenin yaşı", self.approval_age)
        stats.addRow("Son onay saati", self.last_approved)
        stats.addRow("Son hassas tespitler", self.finding_count)
        stats.addRow("Geçici korunan alan", self.guarded_count)
        stats.addRow("Son kare hareket takibi", self.motion_status)
        stats.addRow("Son hata", self.last_error)
        stats.addRow("Uçtan uca ve gösterim beklemesi", self.display_latency)

        self.pages = QStackedWidget()
        self.tabs = self.pages
        overview = self._tab()
        overview.setSpacing(9)
        source_actions = row(source_label)
        source_actions.addWidget(self.source, 1)
        source_actions.addWidget(self.region_button)
        source_actions.addWidget(self.window_button)
        profile_label = QLabel("Profil")
        profile_label.setBuddy(self.profile)
        overview.addLayout(source_actions)
        session_actions = row(self.start_button, self.pause_button, self.stop_button, self.add_mask)
        session_actions.addStretch()
        session_actions.addWidget(self.share_button)
        overview.addLayout(session_actions)
        card = QFrame()
        card.setObjectName("monitor")
        preview = QVBoxLayout(card)
        preview.setContentsMargins(12, 9, 12, 9)
        preview.setSpacing(6)
        heading = row(label("Paylaşım görüntüsü", "section"))
        heading.addStretch()
        heading.addWidget(profile_label)
        heading.addWidget(self.profile)
        self.preview_toggle = button("Önizlemeyi kapat", self._toggle_preview, "quiet")
        self.preview_toggle.setToolTip("Tam ekran yakalamada kontrol panelinin çakışmasını önlemek için canlı önizlemeyi kapatıp açın.")
        heading.addWidget(self.preview_toggle)
        self.details_button = button("Ayrıntılar →", lambda: self.tabs.setCurrentIndex(3), "quiet")
        heading.addWidget(self.details_button)
        preview.addLayout(heading)
        self.telemetry = QFrame()
        self.telemetry.setObjectName("telemetry")
        telemetry = QHBoxLayout(self.telemetry)
        telemetry.setContentsMargins(0, 5, 0, 5)
        telemetry.setSpacing(8)
        self.summary_values = {}
        for key, title, tip in (
            ("share", "PAYLAŞIM FPS", "Saniyede yayımlanan farklı onaylı kare. Sabit ekranda düşük olabilir."),
            ("capture", "YAKALAMA FPS", "Yakalama hızı; paylaşımın güncellenme hızı değildir."),
            ("ocr", "OCR SÜRESİ", "Son tamamlanan metin analizinin süresi."),
            ("age", "GÖRÜNTÜ YAŞI", "Gösterilen karenin yakalanmasından beri geçen süre."),
            ("masks", "MASKE", "Son onaylı karedeki maske sayısı."),
        ):
            column = QVBoxLayout()
            column.setSpacing(3)
            caption = label(title, "metricCaption")
            value = label("—", "metricValue")
            value.setAccessibleName(title)
            caption.setToolTip(tip)
            value.setToolTip(tip)
            column.addWidget(caption)
            column.addWidget(value)
            telemetry.addLayout(column, 1)
            self.summary_values[key] = value
        preview.addWidget(self.telemetry)
        status_area = QWidget()
        status_layout = QVBoxLayout(status_area)
        status_layout.setContentsMargins(0, 0, 0, 0)
        status_layout.setSpacing(0)
        self.analysis_notice = label("", "analysisNotice")
        self.analysis_notice.setVisible(False)
        status_layout.addWidget(self.analysis_notice)
        status_layout.addWidget(self.preview_note)
        status_layout.addWidget(self.status)
        preview.addWidget(status_area)
        preview.addWidget(self.preview, 1)
        self.screen_debug_panel = label("", "debugPanel")
        self.screen_debug_panel.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.screen_debug_panel.setVisible(False)
        preview.addWidget(self.screen_debug_panel)
        masks = QHBoxLayout()
        masks.setSpacing(6)
        masks.addStretch()
        masks.addWidget(self.mask_list)
        for action in (self.edit_mask, self.remove_mask, self.clear_masks):
            masks.addWidget(action)
        preview.addLayout(masks)
        overview.addWidget(card, 1)
        camera_page = self._tab()
        self.camera_tab = CameraControlTab(worker=camera_worker)
        camera_page.addWidget(self.camera_tab, 1)
        protection = self._tab()
        protection.setSpacing(8)

        def section_card(parent_layout, title: str, subtitle: str | None = None):
            frame = QFrame()
            frame.setObjectName("protectionCard")
            box = QVBoxLayout(frame)
            box.setContentsMargins(12, 9, 12, 9)
            box.setSpacing(6)
            box.addWidget(label(title, "section"))
            if subtitle:
                box.addWidget(label(subtitle, "muted"))
            parent_layout.addWidget(frame)
            return box

        def protection_card(title: str, subtitle: str | None = None):
            return section_card(protection, title, subtitle)

        # 1. Profil seçimi
        profile_card = protection_card("Koruma profili")
        self.reset_profile_button = button("Profili sıfırla", self._reset_active_profile, "quiet")
        profile_row = QHBoxLayout()
        profile_row.setSpacing(8)
        profile_row.addWidget(self.protection_profile, 1)
        profile_row.addWidget(self.reset_profile_button)
        profile_card.addLayout(profile_row)

        # 2. Metin ve kimlik kuralları (OCR)
        text_card = protection_card(
            "Metin ve kimlik koruması (OCR)",
            "Seçilmeyen veriler görünür kalabilir.",
        )
        text_actions = QHBoxLayout()
        text_actions.setSpacing(6)
        text_actions.addWidget(button("Tümünü seç", lambda: self._set_all_text_categories(True), "quiet"))
        text_actions.addWidget(button("Temizle", lambda: self._set_all_text_categories(False), "quiet"))
        text_actions.addStretch()
        text_card.addLayout(text_actions)
        text_grid = QGridLayout()
        text_grid.setHorizontalSpacing(18)
        text_grid.setVerticalSpacing(6)
        for idx, check in enumerate(self.categories.values()):
            text_grid.addWidget(check, idx // 2, idx % 2)
        text_card.addLayout(text_grid)

        # 3. Görsel nesne koruması (YOLOE + QR)
        visual_card = protection_card("Görsel nesne koruması")
        visual_card.addWidget(self.yolo)
        yolo_grid = QGridLayout()
        yolo_grid.setContentsMargins(20, 0, 0, 0)
        yolo_grid.setHorizontalSpacing(18)
        yolo_grid.setVerticalSpacing(6)
        for idx, check in enumerate(self.yolo_categories.values()):
            yolo_grid.addWidget(check, idx // 2, idx % 2)
        visual_card.addLayout(yolo_grid)
        visual_card.addWidget(self.yolo_note)

        # 4. Proaktif kalkanlar (0 ms gecikmesiz koruma)
        shield_card = protection_card("Proaktif kalkanlar")
        self.uia_shield.setToolTip("Odaklanılan parola, IBAN, TCKN ve kart kutularını yazmaya başlamadan önce maskeler.")
        self.notification_shield.setToolTip("Sağ kenardan açılan Windows, WhatsApp, Slack, Teams ve e-posta bildirimlerini anında gizler.")
        self.smart_fields.setToolTip("OCR etiketlerine komşu dolu giriş kutularını geometrik olarak tespit eder.")
        shield_card.addWidget(self.uia_shield)
        shield_card.addWidget(self.notification_shield)
        shield_card.addWidget(self.smart_fields)

        # 5. Maskeleme hassasiyeti
        mask_card = protection_card("Maskeleme hassasiyeti")
        mask_options = QFormLayout()
        mask_options.setSpacing(8)
        mask_options.addRow("Maske güvenlik payı", self.mask_padding)
        mask_options.addRow(self.mask_invalid)
        mask_card.addLayout(mask_options)
        protection.addStretch()
        performance = self._tab()
        performance.setSpacing(8)
        stats_card = section_card(performance, "Canlı sistem ölçümleri")
        stats.setSpacing(8)
        stats_card.addLayout(stats)
        performance.addStretch()
        advanced = self._tab()
        advanced.setSpacing(8)
        capture_card = section_card(advanced, "Yakalama ve analiz")
        source_row.setSpacing(8)
        self.virtual_camera_setup_button = button("Sanal kamera kurulumu", self.camera_tab._show_virtual_camera_setup)
        source_row.addRow("Sanal kamera", self.virtual_camera_setup_button)
        capture_card.addLayout(source_row)

        appearance_card = section_card(advanced, "Görünüm ve kısayollar")
        appearance = QFormLayout()
        appearance.setSpacing(8)
        appearance.addRow("Tema", self.theme)
        appearance.addRow(self.preview_enabled)
        self.shortcut = None
        self.shortcut_keys = QComboBox()
        self.shortcut_keys.addItems(PANIC_KEY_CHOICES)
        self.shortcut_scope = label("", "muted")
        appearance.addRow("Acil karartma kısayolu", self.shortcut_keys)
        appearance.addRow("", self.shortcut_scope)
        appearance_card.addLayout(appearance)

        debug_card = section_card(advanced, "Geliştirici")
        self.debug_mode = QCheckBox("Debug modu")
        self.debug_mode.setChecked(False)
        self.debug_mode.toggled.connect(self._debug_mode_changed)
        debug_card.addWidget(self.debug_mode)
        self.debug_options_panel = QWidget()
        debug_opts_layout = QVBoxLayout(self.debug_options_panel)
        debug_opts_layout.setContentsMargins(16, 4, 0, 2)
        debug_opts_layout.setSpacing(4)
        self.debug_options: dict[str, QCheckBox] = {}
        debug_groups = (
            ("Ekran paylaşımı", (
                ("screen_boxes", "Maske kutuları ve kategori/kaynak etiketleri"),
                ("screen_timings", "Ayrıntılı süre dökümü (plan, OCR, YOLO, tespit, maske ms)"),
                ("screen_regional", "Bölgesel tarama, piksel yeniden kullanım ve koruma sayaçları"),
                ("screen_ids", "Kare ID, bekleyen kare, yakalama yöntemi ve hata durumu"),
                ("screen_hud", "Önizleme üstü canlı HUD özeti"),
            )),
            ("Kamera", (
                ("camera_candidates", "Kişi aday kutuları, ID, skor ve alan (px)"),
                ("camera_timings", "YOLO, Tracker, Maske süreleri ve backend bilgisi"),
                ("camera_identity", "Yüz kaydı, benzerlik oranı (%), takip skoru ve yabancı sayısı"),
                ("camera_cleanplate", "Maskeleme oranı (%), temiz arka plan kapsamı ve etiketler"),
                ("camera_frames", "Kare nesli, işlenen/düşen/bayat kareler ve durum sebebi"),
            )),
        )
        for group_title, items in debug_groups:
            debug_opts_layout.addWidget(label(group_title, "eyebrow"))
            for key, caption in items:
                cb = QCheckBox(caption)
                cb.setChecked(True)
                cb.toggled.connect(self._debug_mode_changed)
                self.debug_options[key] = cb
                debug_opts_layout.addWidget(cb)
        debug_bulk = QHBoxLayout()
        debug_bulk.setSpacing(6)
        debug_bulk.addWidget(button("Tümünü seç", lambda: self._set_all_debug_options(True), "quiet"))
        debug_bulk.addWidget(button("Tümünü kaldır", lambda: self._set_all_debug_options(False), "quiet"))
        debug_bulk.addStretch()
        debug_opts_layout.addLayout(debug_bulk)
        self.debug_options_panel.setVisible(False)
        debug_card.addWidget(self.debug_options_panel)

        advanced.addWidget(button("Varsayılan ayarlara dön", self._restore_defaults),
                           alignment=Qt.AlignmentFlag.AlignLeft)
        advanced.addStretch()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = QFrame()
        header.setObjectName("header")
        navigation = QHBoxLayout(header)
        navigation.setContentsMargins(10, 5, 10, 5)
        navigation.setSpacing(4)
        title = label("Screen Guard", "title")
        title.setWordWrap(False)
        navigation.addWidget(title)
        navigation.addSpacing(4)
        pages = []
        def select_page(index):
            self.pages.setCurrentIndex(index)
            sync_navigation(index)

        def sync_navigation(index):
            for page, item in enumerate(pages):
                item.setChecked(page == index)

        for index, name in enumerate(("Ekran", "Kamera", "Koruma", "Performans", "Ayarlar")):
            item = button(name, lambda checked=False, page=index: select_page(page), "navigation")
            item.setCheckable(True)
            navigation.addWidget(item)
            pages.append(item)
        self.screen_button = pages[0]
        self.camera_button = pages[1]
        sync_navigation(0)
        self.pages.currentChanged.connect(sync_navigation)
        navigation.addStretch()
        navigation.addWidget(self.panic_button)
        layout.addWidget(header)
        layout.addWidget(self.pages, 1)
        self._update_mask_list()
        self._load_settings()
        self._apply_theme()
        self._set_shortcut()
        self._update_profile_note()
        self.profile.currentIndexChanged.connect(self._profile_changed)
        self.theme.currentIndexChanged.connect(self._apply_theme)
        self.shortcut_keys.currentIndexChanged.connect(self._set_shortcut)
        self.mask_padding.valueChanged.connect(self._mask_options_changed)
        self.mask_invalid.toggled.connect(self._mask_options_changed)
        self.target_fps.valueChanged.connect(self._target_fps_changed)
        self.preview_enabled.toggled.connect(self.refresh)
        self.preview.selected.connect(self._mask_selected)
        self.preview.inspected.connect(self._inspect_masks)
        self.tabs.currentChanged.connect(self.refresh)
        app = QApplication.instance()
        for screen in app.screens():
            self._watch_screen(screen)
        app.screenAdded.connect(self._screen_added)
        app.screenRemoved.connect(self._refresh_monitors)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self._presentation_timer = QTimer(self)
        self._presentation_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._presentation_timer.setInterval(16)
        self._presentation_timer.timeout.connect(self._present_share)
        self._presentation_timer.start()
        self.refresh()

    def _tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        page = QWidget()
        page.setObjectName("tab")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(9)
        scroll.setWidget(page)
        self.pages.addWidget(scroll)
        return layout

    def _watch_screen(self, screen):
        screen.geometryChanged.connect(self._source_changed)
        screen.logicalDotsPerInchChanged.connect(self._source_changed)

    def _screen_added(self, screen):
        self._watch_screen(screen)
        self._refresh_monitors()

    def _refresh_monitors(self, *_):
        if self.closing:
            return
        current = self.source.currentData()
        try:
            with MSS() as desktop:
                choices = monitor_choices(desktop.monitors[1:])
        except (ScreenShotError, OSError):
            self._source_changed()
            return
        window_selected = current is not None and current.window is not None
        if window_selected:
            choices.append((self.source.currentText(), current))
        with QSignalBlocker(self.source):
            self.source.clear()
            for name, choice in choices:
                self.source.addItem(name, choice)
            self.source.setCurrentIndex(self.source.findData(current))
        if window_selected:
            return
        if self.running and self.source.currentData() is None:
            self.pause_capture()
        self._source_changed()

    def _apply_theme(self):
        dark = self.theme.currentData() == "dark"
        self.setStyleSheet(control_style(dark))
        for item in self.findChildren(QPushButton, "navigation"):
            item.ensurePolished()
            item.setMinimumWidth(item.sizeHint().width())
        for control, symbol in ((self.start_button, QStyle.StandardPixmap.SP_MediaPlay),
                                (self.pause_button, QStyle.StandardPixmap.SP_MediaPause),
                                (self.stop_button, QStyle.StandardPixmap.SP_MediaStop)):
            pixmap = self.style().standardIcon(symbol).pixmap(16, 16)
            painter = QPainter(pixmap)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            painter.fillRect(pixmap.rect(), QColor("#f3effa" if dark or control is self.start_button else "#262035"))
            painter.end()
            control.setIcon(QIcon(pixmap))

    def _set_shortcut(self):
        if self.shortcut is not None:
            self.shortcut.close()
        keys = self.shortcut_keys.currentText()
        self.shortcut = PanicShortcut(self, self.panic, keys)
        scope = "Windows genelinde" if self.shortcut.hwnd else "Uygulama odağındayken"
        self.shortcut_scope.setText(scope)
        self.panic_button.setToolTip(f"{keys} · {scope}")

    def _selected_categories(self):
        return frozenset(category for category, check in self.categories.items() if check.isChecked())

    def _update_profile_note(self):
        preset = PROFILES.get(self.profile.currentData())
        self.profile.setToolTip(preset[-1] if preset else "Yakalama ve koruma seçeneklerini ayrı ayrı belirleyin.")

    def _profile_defaults(self, profile):
        preset = PROFILES.get(profile)
        regional, motion = self.defaults
        padding, invalid, fps = self.mask_defaults
        return {
            "engines/capture": "dxcam" if preset else "mss",
            "engines/ocr": "gpu" if preset else "cpu",
            "analysis/regional": True if preset else regional,
            "analysis/motion": preset[1] if preset else motion,
            "analysis/yolo": False,
            "analysis/fields": preset[2] if preset else False,
            "analysis/uiaShield": False,
            "analysis/notificationShield": False,
            "analysis/maskPadding": padding,
            "analysis/maskInvalid": invalid,
            "analysis/targetFps": fps,
            "protection/categories": "|".join(Category),
            "protection/yoloCategories": "|".join(YOLO_LABELS),
        }

    def _profile_values(self):
        return {
            "engines/capture": self.capture_backend.currentData(),
            "engines/ocr": self.ocr_engine.currentData(),
            "analysis/regional": self.ocr_mode.currentData(),
            "analysis/motion": self.motion.isChecked(),
            "analysis/yolo": self.yolo.isChecked(),
            "analysis/fields": self.smart_fields.isChecked(),
            "analysis/uiaShield": self.uia_shield.isChecked(),
            "analysis/notificationShield": self.notification_shield.isChecked(),
            "analysis/maskPadding": self.mask_padding.value(),
            "analysis/maskInvalid": self.mask_invalid.isChecked(),
            "analysis/targetFps": self.target_fps.value(),
            "protection/categories": "|".join(key for key in Category if self.categories[key].isChecked()),
            "protection/yoloCategories": "|".join(key for key, check in self.yolo_categories.items() if check.isChecked()),
        }

    def _apply_profile(self, profile, values):
        self._active_profile = profile
        self.reset_profile_button.setVisible(profile in PROFILES)
        for box, value in ((self.profile, profile), (self.protection_profile, profile),
                           (self.capture_backend, values["engines/capture"]),
                           (self.ocr_engine, values["engines/ocr"]), (self.ocr_mode, values["analysis/regional"])):
            with QSignalBlocker(box):
                index = box.findData(value)
                box.setCurrentIndex(max(0, index))
        categories = values["protection/categories"].split("|")
        yolo_categories = frozenset(values["protection/yoloCategories"].split("|")) & visual_yolo.SCREEN_YOLO_DEFAULTS
        for check, value in ((self.motion, values["analysis/motion"]),
                             (self.yolo, values["analysis/yolo"]),
                             (self.smart_fields, values["analysis/fields"]),
                             (self.uia_shield, values.get("analysis/uiaShield", False)),
                             (self.notification_shield, values.get("analysis/notificationShield", False)),
                             (self.mask_invalid, values["analysis/maskInvalid"]),
                             *((check, key.value in categories) for key, check in self.categories.items())):
            with QSignalBlocker(check):
                check.setChecked(value)
        for key, check in self.yolo_categories.items():
            with QSignalBlocker(check):
                check.setChecked(key in yolo_categories)
        self._enable_yolo_categories(self.yolo.isChecked())
        self._update_yolo_note()
        for spin, value in ((self.mask_padding, values["analysis/maskPadding"]), (self.target_fps, values["analysis/targetFps"])):
            with QSignalBlocker(spin):
                spin.setValue(value)
        regional = self.ocr_mode.currentData()
        self.motion.setEnabled(regional)
        self._update_profile_note()
        self._discard_edit()
        self.session.apply_profile(self.capture_backend.currentData(), self.ocr_engine.currentData(),
                                   self.motion.isChecked(), False, self.smart_fields.isChecked(),
                                   regional, self._selected_categories(), padding=self.mask_padding.value(),
                                   include_invalid=self.mask_invalid.isChecked(), fps=self.target_fps.value(),
                                   yolo=self.yolo.isChecked(),
                                   yolo_categories=yolo_categories)
        if hasattr(self.session, "set_uia_shield"):
            self.session.set_uia_shield(self.uia_shield.isChecked())
        if hasattr(self.session, "set_notification_shield"):
            self.session.set_notification_shield(self.notification_shield.isChecked())
        self._blank_preview()
        self.share.present(None)

    def _fit_window(self, saved=None):
        area = self.screen().availableGeometry()
        limit = area.size() - QSize(32, 64)
        self.setMinimumSize(QSize(744, 570).boundedTo(limit))
        preferred = QSize(1200, 820)
        if isinstance(saved, QSize) and not saved.isEmpty():
            preferred = saved
        self.resize(preferred.boundedTo(limit))
        self.move(area.center() - self.rect().center())

    def _load_settings(self):
        prefs = self.settings
        profile = self.initial_profile
        if prefs is not None:
            self.theme.setCurrentIndex(1 if prefs.value("ui/theme", "light", str) == "dark" else 0)
            size = prefs.value("ui/size", QSize())
            if isinstance(size, QSize) and size.isValid():
                self._fit_window(size)
            self.preview_enabled.setChecked(prefs.value("ui/preview", True, bool))
            self.debug_mode.setChecked(prefs.value("debug/enabled", False, bool))
            for key, cb in self.debug_options.items():
                cb.setChecked(prefs.value(f"debug/{key}", True, bool))
            keys = prefs.value("ui/panicShortcut", PANIC_KEYS, str)
            if keys in PANIC_KEY_CHOICES:
                self.shortcut_keys.setCurrentText(keys)
            profile = prefs.value("protection/profile", profile, str)
        if profile not in PROFILES and profile != "custom":
            profile = "custom"
        for key in ("custom", *PROFILES):
            defaults = self._profile_defaults(key)
            prefix = f"profiles/{key}/"
            if prefs is not None and (prefs.contains(prefix + "engines/capture") or key == profile):
                # Older builds stored only the active profile.
                if not prefs.contains(prefix + "engines/capture"):
                    prefix = ""
                defaults = {name: prefs.value(prefix + name, value, type(value)) for name, value in defaults.items()}
            self._profiles[key] = defaults
        self._apply_profile(profile, {**self._profiles[profile], **self._startup_overrides})

    def _remember_active_profile(self):
        values = self._profile_values()
        previous = self._profiles[self._active_profile]
        for name, value in self._startup_overrides.items():
            if values[name] == value:
                values[name] = previous[name]
        self._profiles[self._active_profile] = values

    def _save_settings(self):
        if self.settings is None:
            return
        self._remember_active_profile()
        values = {
            "ui/theme": self.theme.currentData(), "ui/size": self.size(), "ui/preview": self.preview_enabled.isChecked(),
            "ui/panicShortcut": self.shortcut_keys.currentText(), "protection/profile": self._active_profile,
            "debug/enabled": self.debug_mode.isChecked(),
            **{f"debug/{key}": cb.isChecked() for key, cb in self.debug_options.items()},
        }
        for key, value in values.items():
            self.settings.setValue(key, value)
        for profile, preferences in self._profiles.items():
            for name, value in preferences.items():
                self.settings.setValue(f"profiles/{profile}/{name}", value)
        self.settings.sync()

    def _reset_active_profile(self):
        if self._active_profile not in PROFILES:
            return
        self._startup_overrides.clear()
        defaults = self._profile_defaults(self._active_profile)
        self._profiles[self._active_profile] = defaults
        self._apply_profile(self._active_profile, defaults)
        self.refresh()

    def _restore_defaults(self):
        self._startup_overrides.clear()
        self._profiles = {key: self._profile_defaults(key) for key in ("custom", *PROFILES)}
        self._apply_profile(self.initial_profile, self._profiles[self.initial_profile])
        self.theme.setCurrentIndex(0)
        self.preview_enabled.setChecked(True)
        self.debug_mode.setChecked(False)
        for cb in self.debug_options.values():
            cb.setChecked(True)
        self.shortcut_keys.setCurrentText(PANIC_KEYS)
        self._fit_window()
        self._debug_mode_changed()
        self.refresh()
        self._save_settings()

    def _set_all_debug_options(self, checked: bool) -> None:
        for cb in self.debug_options.values():
            cb.blockSignals(True)
            cb.setChecked(checked)
            cb.blockSignals(False)
        self._debug_mode_changed()

    def _debug_mode_changed(self, *_args) -> None:
        enabled = self.debug_mode.isChecked()
        self.debug_options_panel.setVisible(enabled)
        opts = {key: cb.isChecked() for key, cb in self.debug_options.items()} if enabled else {}
        if not enabled:
            self.screen_debug_panel.setVisible(False)
            self.screen_debug_panel.setText("")
            self.preview.set_debug_overlay(False)
        self.camera_tab.set_debug_options(enabled, opts)
        if not self.closing:
            self.refresh()

    def _profile_changed(self, index):
        profile = self.profile.itemData(index)
        if profile in self._profiles and profile != self._active_profile:
            self._remember_active_profile()
            self._startup_overrides.clear()
            self._apply_profile(profile, self._profiles[profile])
            self.refresh()

    def _set_all_text_categories(self, checked: bool) -> None:
        for check in self.categories.values():
            with QSignalBlocker(check):
                check.setChecked(checked)
        self._category_changed()

    def _selected_yolo_categories(self):
        return frozenset(key for key, check in self.yolo_categories.items() if check.isChecked())

    def _enable_yolo_categories(self, enabled):
        for check in self.yolo_categories.values():
            check.setEnabled(enabled)

    def _update_yolo_note(self):
        if not self.yolo.isChecked():
            role = "muted"
            text = "Kapalı. Açıldığında seçili görsel öğeler (QR, yüz, kimlik, kart) OCR'a ek olarak maskelenir."
        else:
            warning = _yolo_prerequisite_warning()
            if warning is not None:
                role = "analysisNotice"
                text = warning
            elif not self._selected_yolo_categories():
                role = "analysisNotice"
                text = "YOLOE açık ancak seçili görsel kategori yok. En az bir kategori (ör. QR kod) seçin."
            else:
                role = "muted"
                text = ("Etkin. Yerel YOLOE GPU modeli ve QR algılayıcı çalışır; "
                        "model veya GPU başarısız olursa ham kare yayınlanmaz.")
        if self.yolo_note.objectName() != role:
            self.yolo_note.setObjectName(role)
            style = self.yolo_note.style()
            style.unpolish(self.yolo_note)
            style.polish(self.yolo_note)
        self.yolo.setToolTip(text)
        self.yolo_note.setText(text)
        self.yolo_note.setVisible(role == "analysisNotice")

    def _yolo_changed(self, enabled: bool) -> None:
        self._enable_yolo_categories(enabled)
        self._update_yolo_note()
        self._discard_edit()
        self.session.set_yolo(enabled)
        if enabled:
            self._blank_preview()
            self.share.present(None)
        self.refresh()

    def _yolo_categories_changed(self):
        selected = self._selected_yolo_categories()
        self._discard_edit()
        self._update_yolo_note()
        self.session.set_yolo_categories(selected)
        if self.yolo.isChecked():
            self._blank_preview()
            self.share.present(None)
        self.refresh()

    def _category_changed(self):
        self._discard_edit()
        self.session.set_categories(self._selected_categories())
        self.refresh()

    def _mask_options_changed(self, *_):
        self._discard_edit()
        self.session.set_mask_options(self.mask_padding.value(), self.mask_invalid.isChecked())
        self.refresh()

    def _target_fps_changed(self, fps):
        self.session.set_target_fps(fps)

    def start_capture(self) -> None:
        if self.closing or self._picker is not None or self.source.currentData() is None:
            return
        self._idle_preview.set_target(None)
        if self.hold:
            self._discard_edit()
            self.hold = None
            self._blank_preview()
            self.session.resume()
        if not self.running and self.source.currentData() is not None:
            self.running = True
            self._source_changed()
        self.refresh()

    def stop_capture(self) -> None:
        self.running, self.hold = False, None
        self._source_changed()

    def pause_capture(self):
        if self.running and self.hold is None:
            self.session.suspend()
            self.hold = "paused"
            self.refresh()

    def panic(self):
        if self.closing:
            return
        self._idle_preview.set_target(None)
        self.session.suspend(blackout=True)
        self.hold = "panic"
        self._discard_edit()
        self._blank_preview()
        self.share.present(None)
        self.camera_tab.panic()
        if self._picker is not None:
            self._picker.close()
        self.refresh()

    def _discard_edit(self):
        self._editor_output = None
        self._edit_index = None
        self.preview.arm(False)

    def _source_activated(self, *_):
        if self.closing:
            return
        if not self.running and self.hold is None:
            self._idle_preview.set_target(self.source.currentData())
            self._idle_preview.request_refresh()
            self.refresh()

    def _source_changed(self, *_):
        if self.closing:
            return
        if self._picker is not None:
            self._picker.close()
        self._discard_edit()
        self._manual_source, self._manual = None, ()
        self._update_mask_list()
        self._blank_preview()
        self.share.present(None)
        if self.running or self.hold is None:
            choice = self.source.currentData() if self.running else None
            if choice is None and self.hold is not None:
                self.session.configure(None, keep_hold=True)
            else:
                self.session.configure(choice)
        if not self.running and self.hold is None:
            self._idle_preview.set_target(self.source.currentData())
        else:
            self._idle_preview.set_target(None)
        self.refresh()

    def _pick_window(self):
        choices = list_windows()
        if not choices:
            QMessageBox.information(self, "Pencere seç", "Yakalanabilir bir pencere bulunamadı.")
            return
        items = [f"{index}. {name[:90]}" for index, (name, _) in enumerate(choices, 1)]
        item, ok = QInputDialog.getItem(self, "Pencere seç", "Yakalanacak pencere", items, 0, False)
        if not ok:
            return
        name, selected = choices[items.index(item)]
        choice = SourceChoice(0, None, window=selected)
        # Keep only the current window entry. A fresh selection binds a fresh target.
        with QSignalBlocker(self.source):
            for index in range(self.source.count() - 1, -1, -1):
                if self.source.itemData(index).window is not None:
                    self.source.removeItem(index)
            self.source.addItem(f"Pencere · {name[:80]}", choice)
            self.source.setCurrentIndex(self.source.count() - 1)
        self._source_changed()

    def _pick_region(self):
        choice = self.source.currentData()
        if choice is None or choice.window is not None or self._picker is not None:
            return
        try:
            monitor, _ = resolve_source(SourceChoice(choice.number, choice.monitor_id))
        except (ScreenShotError, OSError, ValueError):
            self.status.setText(STATUS["source"])
            return
        screen = qt_screen(monitor)
        if screen is None:
            self.status.setText("Monitör eşleştirilemedi. Tam ekran veya sol yarı seçin.")
            return
        self.pause_capture()
        picker = RegionPicker(screen, (monitor["width"], monitor["height"]))
        self._picker = picker
        picker.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        picker.destroyed.connect(self._picker_closed)
        picker.selected.connect(lambda box: self._region_selected(choice, box))
        picker.show()
        picker.raise_()
        picker.activateWindow()
        self.start_button.setEnabled(False)

    def _picker_closed(self):
        self._picker = None
        self.refresh()

    def _region_selected(self, monitor, box):
        if box is None:
            return
        choice = SourceChoice(monitor.number, monitor.monitor_id, box)
        index = self.source.findData(choice)
        if index < 0:
            self.source.addItem(f"Ekran {choice.number} · Bölge ({box[0]}, {box[1]}) · {box[2]} × {box[3]}", choice)
            index = self.source.count() - 1
        self.source.setCurrentIndex(index)

    def _arm_mask(self, index):
        self.pause_capture()
        view = self.session.snapshot()
        output = self._editor_output or view.output
        if output is not None and output.frame_id is not None and view.source is not None and self.hold == "paused":
            self._editor_output = output
            self._edit_index = index
            self.preview.arm(True)
        self.refresh()

    def _mask_selected(self, selection):
        view = self.session.snapshot()
        if self.hold != "paused" or self._edit_index is None or view.source != self._manual_source:
            return
        box = physical_box(selection, self.preview.image_rect(), view.source.size)
        if box is None:
            return
        boxes = list(self._manual)
        if self._edit_index < 0:
            boxes.append(box)
        else:
            boxes[self._edit_index] = box
        self._commit_masks(tuple(boxes))

    def _remove_mask(self):
        index = self.mask_list.currentIndex()
        if 0 <= index < len(self._manual):
            self._commit_masks(self._manual[:index] + self._manual[index + 1:])

    def _commit_masks(self, boxes):
        if self._manual_source is None or not self.session.set_manual_masks(self._manual_source, boxes):
            return
        self.share.present(None)
        self._manual = boxes
        self._edit_index = None
        self.preview.arm(False)
        self._update_mask_list()
        self.refresh()

    def _update_mask_list(self):
        self.mask_list.clear()
        for number, (x, y, width, height) in enumerate(self._manual, 1):
            self.mask_list.addItem(f"Maske {number} · {width} × {height}")
            self.mask_list.setItemData(number - 1, f"Kaynak pikseli ({x}, {y})", Qt.ItemDataRole.ToolTipRole)
        for item in (self.mask_list, self.edit_mask, self.remove_mask, self.clear_masks):
            item.setVisible(bool(self._manual))

    def _inspect_masks(self, details):
        descriptions = []
        for detail in details:
            key = detail.category
            if isinstance(key, Category):
                category = CATEGORY_LABELS.get(key, "")
            elif isinstance(key, str) and key.startswith("yolo:"):
                category = YOLO_LABELS.get(key.removeprefix("yolo:"), key.removeprefix("yolo:"))
            else:
                category = ""
            source = MASK_ORIGINS.get(detail.origin, detail.origin)
            status = " · Doğrulandı" if detail.status == Status.VERIFIED else ""
            descriptions.append(f"{category} · {source}{status}" if category else source)
        self._mask_detail = " / ".join(dict.fromkeys(descriptions))
        self.refresh()

    def _toggle_preview(self):
        self.preview_enabled.setChecked(not self.preview_enabled.isChecked())

    def _blank_preview(self):
        self._mask_detail = ""
        self.preview.present(None)
        if self._preview_registered:
            self.session.set_preview_window(None)
            self._preview_registered = False

    def _render_preview(self, view):
        preview_on = self.preview_enabled.isChecked()
        self.preview_toggle.setText("Önizlemeyi kapat" if preview_on else "Önizlemeyi aç")
        on_overview = self.tabs.currentIndex() == 0
        selected = on_overview and preview_on
        self.preview.setVisible(on_overview)
        if not self.running and self.hold is None:
            choice = self.source.currentData()
            want_idle = selected and self.isVisible() and not self.isMinimized() and choice is not None
            self._idle_preview.set_target(choice if want_idle else None)
            idle = self._idle_preview.snapshot()
            try:
                overlap = (want_idle and choice.window is None and idle.region is not None
                           and share_overlaps(int(self.winId()), idle.region))
            except (AttributeError, OSError):
                overlap = True
            show_idle = want_idle and idle.choice == choice and idle.frame is not None and not overlap
            if show_idle:
                self.preview.present_unmasked(idle.frame, idle.captured_at)
            else:
                self._blank_preview()
            self.preview_warning.setVisible(show_idle)
            if not preview_on:
                note = "Canlı önizleme kapalı · Kontrol paneli yakalamayı engellemez."
            elif overlap:
                note = "Canlı önizleme için kontrol penceresini yakalama alanı dışına taşıyın."
            elif show_idle:
                note = "Maskeleme kapalı · Paylaşım penceresi Başlat’a basılana kadar siyah kalır."
            else:
                note = ""
            self.preview_note.setText(note)
            self.preview_open_button.setVisible(not preview_on)
            self.preview_empty.setVisible(preview_on and not show_idle)
            empty_text = ("Önizleme yakalama alanında" if overlap else
                          STATUS.get(idle.status, "Önizleme bekleniyor")
                          if idle.status in ("window_lost", "window_hidden") else "Önizleme bekleniyor")
            self.preview_empty.setText(empty_text)
            self.add_mask.setEnabled(False)
            self.edit_mask.setEnabled(False)
            for control in (self.mask_list, self.remove_mask, self.clear_masks):
                control.setEnabled(False)
            return

        self._idle_preview.set_target(None)
        self.preview_warning.setVisible(False)
        output = (self._editor_output or view.output) if self.hold == "paused" else view.output
        recovering = bool(output and output.failure == "Hassas alan kapsamı")
        has_frame = output is not None and output.frame_id is not None and view.source is not None and self.hold != "panic"
        live = self.hold is None and self.running
        try:
            overlap = live and has_frame and not view.source.window and share_overlaps(int(self.winId()), view.source.region)
        except (AttributeError, OSError):
            overlap = True
        allowed = selected and self.isVisible() and not self.isMinimized() and has_frame and not overlap
        if allowed:
            if not view.source.window and not self._preview_registered:
                self.session.set_preview_window(int(self.winId()))
                self._preview_registered = True
            self.preview.present(output)
        else:
            self._blank_preview()
        if self._edit_index is not None:
            note = "Alanı sürükleyerek seçin, ardından Devam et’e tıklayın."
        elif not preview_on:
            note = "Canlı önizleme kapalı · Kontrol paneli yakalamayı engellemez."
        elif self.hold == "panic":
            note = "Acil karartma aktif · Devam et düğmesine kadar paylaşım siyah kalır."
        elif overlap:
            note = "Canlı önizleme için kontrol penceresini yakalama alanı dışına taşıyın."
        else:
            note = ""
        if self._mask_detail and self._edit_index is None and allowed:
            note = self._mask_detail
        self.preview_note.setText(note)
        self.preview_open_button.setVisible(not preview_on)
        self.preview_empty.setVisible(preview_on and not allowed)
        self.preview_empty.setText("Önizleme yakalama alanında" if overlap else
                                   "Paylaşım karartıldı" if self.hold == "panic" else "Önizleme bekleniyor")
        editable = has_frame and selected and self.running and not recovering
        self.add_mask.setEnabled(editable)
        self.edit_mask.setEnabled(editable and bool(self._manual))
        for control in (self.mask_list, self.remove_mask, self.clear_masks):
            control.setEnabled(bool(self._manual) and self.hold != "panic")

    def _mode_changed(self) -> None:
        self._discard_edit()
        self.share.present(None)
        self.session.set_regional(self.ocr_mode.currentData())
        self.motion.setEnabled(self.ocr_mode.currentData())
        self.refresh()

    def _motion_changed(self, enabled: bool) -> None:
        self._toggle_analysis(self.session.set_motion, enabled)

    def _toggle_analysis(self, setter, enabled):
        setter(enabled)
        self.refresh()

    def _engine_changed(self) -> None:
        self.session.set_ocr_device(self.ocr_engine.currentData())
        self.refresh()

    def _backend_changed(self) -> None:
        self.session.set_capture_backend(self.capture_backend.currentData())
        self.refresh()

    def open_share(self) -> None:
        if self.closing:
            return
        if not self.positioned:
            screens = QApplication.screens()
            choice = self.source.currentData()
            target = self.screen()
            if choice is not None and not (choice.window or choice.left_half or choice.crop) and len(screens) > 1:
                try:
                    monitor, _ = resolve_source(choice)
                    capture_screen = qt_screen(monitor)
                except (ScreenShotError, OSError, ValueError):
                    capture_screen = None
                target = next((screen for screen in screens if screen is not capture_screen), target)
            area = target.availableGeometry()
            width = min(880, max(240, area.width() // 2 - 45))
            self.share.resize(width, round(width * 9 / 16))
            self.share.move(area.right() - width - 18, area.top() + 65)
            self.positioned = True
        self.session.set_share_window(int(self.share.winId()))
        self.share.show()
        self.share.raise_()
        self.refresh()

    def _toggle_share(self) -> None:
        if self.share.isVisible() and not self.share.isMinimized():
            self.share.close()
            self.refresh()
        else:
            if self.share.isMinimized():
                self.share.showNormal()
            self.open_share()

    def _sync_share_window(self) -> None:
        visible = self.share.isVisible() and not self.share.isMinimized()
        self.share_button.setText("Pencereyi kapat" if visible else "Pencereyi aç")
        self.session.set_share_window(int(self.share.winId()) if visible else None)

    def eventFilter(self, watched, event):
        if watched is self.share and event.type() == QEvent.Type.WindowStateChange:
            self._sync_share_window()
        return super().eventFilter(watched, event)

    def moveEvent(self, event):
        if hasattr(self, "_timer"):
            self.refresh()
        super().moveEvent(event)

    def _present_share(self) -> None:
        if not self.closing and self.share.isVisible() and not self.share.isMinimized():
            view = self.session.snapshot()
            if self.hold == "panic":
                self.share.present_stream(None, None)
            else:
                self.share.present_stream(view.output, view.interim)
        if not self.closing:
            self.camera_tab.present_latest()

    def refresh(self) -> None:
        if self.closing:
            if not self.session.is_alive() and not self.camera_tab.is_alive():
                self.close()
            return
        self.camera_tab.refresh()
        self._sync_share_window()
        view = self.session.snapshot()
        if view.source != self._manual_source:
            self._manual_source, self._manual = view.source, ()
            self._discard_edit()
            self._update_mask_list()
        output = None if self.hold == "panic" else view.output
        metrics = output.metrics if output else None
        self.share.present_stream(output, view.interim if self.hold is None else None)
        self._render_preview(view)
        choice = self.source.currentData()
        self.region_button.setEnabled(choice is not None and choice.window is None and self._picker is None)
        self.capture_backend.setEnabled(choice is None or choice.window is None)
        if view.status == "running" and output:
            state = STATES[output.state]
            if view.model_state in ("loading", "preparing") and output.frame_id is None:
                state = STATUS["preparing"]
            if output.failure:
                state += f" ({output.failure})"
            if view.interim is not None and self.running:
                state += " · Doğrulanan bölgeler güncelleniyor"
            elif output.frame_id is not None and self.running and output.state != FrameState.PROCESSED:
                age = perf_counter() - output.published_at if output.published_at is not None else 0
                state += (f" · Son onaylı kare {age:.0f} sn önce alındı" if age >= 3
                          else " · Son onaylı kare gösteriliyor")
        else:
            state = STATUS.get(view.status, "Kaynak hazırlanıyor")
        if view.status == "failed" and view.last_error == "OCR başlatma":
            state = "OCR işçisi başlatılamadı"
        if view.status == "blocked":
            state += (" Son onaylı kare sabit tutuluyor." if output and output.frame_id is not None
                      else " Paylaşım penceresi ilk onaya kadar siyah.")
        if self.hold == "paused" and not view.status.startswith("window_"):
            state = "Duraklatıldı · Son onaylı kare sabit" if output else "Duraklatıldı · Paylaşım siyah"
        elif self.hold == "panic":
            state = STATUS["panic"]
        self.status.setText(state)
        self.capture_status.setText("Yakalanıyor" if view.status == "running" else STATUS.get(view.status, "—"))
        if view.status in ("stopped", "idle_preparing", "starting", "preparing"):
            method = ("Windows pencere yakalama" if choice and choice.window
                      else self.capture_backend.currentText())
            method += " · Seçili"
        elif view.capture_fallback:
            method = "MSS · DXcam kullanılamadı"
        else:
            method = {"wgc": "Windows pencere yakalama", "dxcam": "DXcam (DXGI)",
                      "mss": "MSS", "auto": "Otomatik"}.get(view.capture_backend, "—")
        self.active_capture.setText(method)
        label = OCR_LABELS[view.ocr_device]
        if view.ocr_fallback:
            label += " · GPU kullanılamadı"
        elif view.status == "preparing":
            label += " hazırlanıyor"
        elif view.status in ("starting", "stopped"):
            label = "—"
        self.active_ocr.setText(label)
        self.model_status.setText({"switching": "RapidOCR hazırlanıyor · mevcut OCR çalışıyor",
                                   "preparing": "GPU hazırlanıyor", "loading": "OCR modeli yükleniyor",
                                   "ready": "OCR hazır", "unavailable": "OCR kullanılamıyor"}
                                  .get(view.model_state, "—"))
        self.gpu_name.setText(view.gpu_name or "—")
        mode = "Bölgesel" if metrics and metrics.mode == "regional" else "Tam"
        main_ms = max(0, metrics.ocr_ms - metrics.context_ocr_ms) if metrics else None
        latency = (f"{mode} · {main_ms / 1000:.2f} sn" if metrics and metrics.times
                   else f"{main_ms / 1000:.2f} sn" if metrics else "—")
        self.ocr_time.setText(latency)
        self.context_ocr_time.setText(f"{metrics.context_ocr_ms:.0f} ms" if metrics and metrics.context_ocr_ms else "—")
        yolo_time = (f"{metrics.yolo_ms:.0f} ms" if metrics and self.yolo.isChecked() else "—")
        if metrics and metrics.yolo_reused and self.yolo.isChecked():
            yolo_time += " · Önceki sonuç kullanıldı"
        self.yolo_time.setText(yolo_time)
        capture_idle = view.status == "running" and view.capture_backend in ("wgc", "dxcam") and view.capture_fps == 0
        capture_label = ("Görüntü sabit" if capture_idle else
                         f"{view.capture_fps:.1f} FPS" if view.capture_fps is not None else "—")
        self.capture_fps.setText(capture_label)
        self.distinct_fps.setText(f"{view.distinct_fps:.1f} FPS" if view.distinct_fps is not None else "—")
        self.approved_fps.setText(f"{view.approved_fps:.1f} FPS" if view.approved_fps is not None else "—")
        interval = metrics.update_ms if metrics else None
        if view.status == "blocked" or self.hold or (self.running and view.status in ("source", "capture", "failed")):
            rate = "0 Hz · duraklatıldı"
        elif output and output.state == FrameState.FAILED:
            rate = "0 Hz · yeni kare yok"
        elif interval and interval > 0:
            rate = f"{1000 / interval:.3f} Hz · son aralık {interval / 1000:.2f} sn"
        else:
            rate = "—"
        self.update_rate.setText(rate)
        now = perf_counter()
        self.image_age.setText(f"{max(0, now - output.captured_at):.1f} sn"
                               if output and output.captured_at is not None else "—")
        self.approval_age.setText(f"{max(0, now - output.published_at):.1f} sn"
                                  if output and output.published_at is not None else "—")
        self.last_approved.setText((datetime.now() - timedelta(seconds=max(0, now - output.published_at))).strftime("%H:%M:%S")
                                   if output and output.published_at is not None else "—")
        self.finding_count.setText(f"{metrics.finding_count} tespit · {metrics.mask_count} maske" if metrics else "—")
        self.guarded_count.setText(str(metrics.guarded_count) if metrics else "—")
        if not self.motion.isChecked() or not self.ocr_mode.currentData():
            self.motion_status.setText("Kapalı")
        elif metrics and output.state == FrameState.PROCESSED:
            self.motion_status.setText(f"{metrics.reused_pixels:,} px yeniden kullanıldı · "
                                       f"{metrics.ocr_pixels:,} px OCR")
        else:
            self.motion_status.setText("Onay bekleniyor")
        errors = {"kaynak": "Kaynak kullanılamıyor", "yakalama": "Ekran yakalanamadı",
                                 "oturum": "Yakalama oturumu sona erdi", "OCR": "OCR işi başarısız",
                                 "OCR başlatma": "OCR işçisi başlatılamadı",
                                 "tespit": "Hassas veri analizi başarısız", "maskeleme": "Maskeleme başarısız",
                                 "Hassas alan kapsamı": "Önceki hassas alan doğrulanamadı",
                                 "Hassas değer konumu": "Hassas değerin satır içindeki konumu doğrulanamadı",
                                 "YOLO görsel tespit": "YOLOE görsel koruma başarısız (yerel model veya GPU kullanılamıyor olabilir)"}
        self.last_error.setText(errors.get(view.last_error, "—"))
        self.summary_values["share"].setText(f"{view.approved_fps:.1f}" if view.approved_fps is not None else "—")
        self.summary_values["capture"].setText(capture_label.removesuffix(" FPS"))
        self.summary_values["ocr"].setText(f"{metrics.ocr_ms:.0f} ms" if metrics else "—")
        self.summary_values["age"].setText(self.image_age.text())
        self.summary_values["masks"].setText(str(metrics.mask_count) if metrics else "—")
        failed = bool(output and output.failure and not self.hold)
        notice = ""
        if failed:
            reason = errors.get(output.failure, output.failure or "Analiz tamamlanamadı")
            effect = ("Son onaylı görüntü gösteriliyor." if output.frame_id is not None
                      else "İlk onaya kadar paylaşım siyah.")
            notice = f"{reason}. {effect}"
        has_notice = bool(notice)
        has_note = bool(self.preview_note.text())
        self.analysis_notice.setText(notice)
        self.analysis_notice.setVisible(has_notice)
        self.preview_note.setVisible(not has_notice and has_note)
        self.status.setVisible(not has_notice and not has_note)
        painted = self.share.painted_at if self.share.isVisible() else None
        self.display_latency.setText(f"{(painted - output.captured_at) * 1000:.0f} ms · "
                                     f"{(painted - output.published_at) * 1000:.0f} ms"
                                     if painted is not None and output and output.captured_at is not None
                                     and output.published_at is not None and painted >= output.published_at else "—")
        self.start_button.setText("Devam et" if self.hold else "Başlat")
        # Enable the next focus target before disabling Start. Otherwise Qt
        # scrolls the page to the distant share button on narrow windows.
        if self.running and self.hold is None:
            self.pause_button.setEnabled(True)
            if self.start_button.hasFocus():
                self.pause_button.setFocus()
        self.start_button.setEnabled((not self.running or self.hold is not None) and self._picker is None
                                     and self.source.currentData() is not None
                                     and self.session.is_alive())
        self.pause_button.setEnabled(self.running and self.hold is None)
        self.stop_button.setEnabled(self.running or self.hold is not None)
        self._update_screen_debug(view, output, metrics)

    def _update_screen_debug(self, view, output, metrics) -> None:
        if not self.debug_mode.isChecked():
            if self.screen_debug_panel.isVisible():
                self.screen_debug_panel.setVisible(False)
                self.screen_debug_panel.setText("")
            self.preview.set_debug_overlay(False)
            return
        opts = {key: cb.isChecked() for key, cb in self.debug_options.items()}
        lines: list[str] = []
        hud: list[str] = []
        if opts.get("screen_timings"):
            if metrics is not None:
                lines.append(
                    f"Süreler: plan {metrics.plan_ms:.1f} ms · OCR {metrics.ocr_ms:.1f} ms · "
                    f"ek OCR {metrics.context_ocr_ms:.1f} ms · YOLO {metrics.yolo_ms:.1f} ms · "
                    f"tespit {metrics.detection_ms:.1f} ms · maske {metrics.mask_ms:.1f} ms · "
                    f"hareket {metrics.motion_ms:.1f} ms · toplam {metrics.total_ms:.1f} ms"
                )
            else:
                lines.append("Süreler: —")
        if opts.get("screen_regional"):
            if metrics is not None:
                total_px = metrics.ocr_pixels + metrics.reused_pixels
                reuse_pct = (metrics.reused_pixels * 100.0 / total_px) if total_px > 0 else 0.0
                lines.append(
                    f"Tarama: mod={metrics.mode} · sebep={metrics.reason} · "
                    f"OCR={metrics.ocr_pixels:,} px · yeniden={metrics.reused_pixels:,} px ({reuse_pct:.0f}%) · "
                    f"YOLO önbellek={'Evet' if metrics.yolo_reused else 'Hayır'} · "
                    f"maske={metrics.mask_count} · bulgu={metrics.finding_count} · geçici koruma={metrics.guarded_count}"
                )
            else:
                lines.append("Tarama: —")
        if opts.get("screen_ids"):
            fid = output.frame_id if output and output.frame_id is not None else "—"
            pid = output.pending_id if output and output.pending_id is not None else "—"
            st = output.state.name if output else "—"
            fail = output.failure or "yok"
            lines.append(
                f"Kare: id={fid} · bekleyen={pid} · durum={st} · yakalama={view.capture_backend} · "
                f"OCR={view.ocr_device} · hata={fail}"
            )
        if opts.get("screen_hud"):
            fps = f"{view.approved_fps:.1f}" if view.approved_fps is not None else "—"
            ocr_s = f"{metrics.ocr_ms:.0f}ms" if metrics else "—"
            yolo_s = f"{metrics.yolo_ms:.0f}ms" if metrics else "—"
            mc = metrics.mask_count if metrics else 0
            gc = metrics.guarded_count if metrics else 0
            hud.append(f"FPS {fps} | OCR {ocr_s} | YOLO {yolo_s}")
            hud.append(f"Maske {mc} | Koruma {gc} | Mod {metrics.mode if metrics else '—'}")
        self.screen_debug_panel.setText("\n".join(lines))
        self.screen_debug_panel.setVisible(bool(lines))
        self.preview.set_debug_overlay(
            True,
            show_boxes=bool(opts.get("screen_boxes")),
            show_hud=bool(opts.get("screen_hud")),
            hud_lines=tuple(hud),
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.closing:
            self.closing = True
            self._presentation_timer.stop()
            self.shortcut.close()
            self._save_settings()
            if self._picker is not None:
                self._picker.close()
            self._discard_edit()
            self._idle_preview.close()
            self._blank_preview()
            self.share.present(None)
            self.share.close()
            self.camera_tab.shutdown()
            self.session.shutdown()
            self.status.setText("Kapatılıyor. Yakalama ve OCR kaynakları serbest bırakılıyor.")
            self.source.setEnabled(False)
            self.ocr_mode.setEnabled(False)
            self.motion.setEnabled(False)
            self.yolo.setEnabled(False)
            self.smart_fields.setEnabled(False)
            self.ocr_engine.setEnabled(False)
            self.capture_backend.setEnabled(False)
            self.profile.setEnabled(False)
            self.protection_profile.setEnabled(False)
            self.shortcut_keys.setEnabled(False)
            self.mask_padding.setEnabled(False)
            self.mask_invalid.setEnabled(False)
            self.target_fps.setEnabled(False)
            for control in (*self.buttons, *self.categories.values(),
                            *self.yolo_categories.values()):
                control.setEnabled(False)
            self.tabs.setCurrentIndex(0)
        if self.session.is_alive() or self.camera_tab.is_alive():
            event.ignore()
        else:
            self._timer.stop()
            event.accept()


def monitor_choices(monitors):
    choices = []
    for number, monitor in enumerate(monitors, start=1):
        key = monitor.get("unique_id")
        screen = qt_screen(monitor)
        display_name = (screen.model() or screen.name()) if screen is not None else monitor.get("name") or "Monitör"
        name = f"Ekran {number} · {display_name} · {monitor['width']} × {monitor['height']}"
        choices.append((name, SourceChoice(number, key)))
        choices.append((f"{name} · Sol yarı", SourceChoice(number, key, left_half=True)))
    return choices


def run_gui(config: AppConfig, args: Namespace) -> int:
    app = QApplication([])
    app.setApplicationName("SensitiveScreenGuard")
    with MSS() as desktop:
        selected = select_monitor(desktop, config.monitor)
        monitors = desktop.monitors[1:]
    choices = monitor_choices(monitors)
    selected_index = 2 * monitors.index(selected)
    if args.region:
        name, choice = choices[selected_index]
        choices.insert(selected_index, (f"{name} · Seçili bölge", SourceChoice(
            choice.number, choice.monitor_id, tuple(args.region))))
    ocr = OcrConfig(args.ocr_preprocess, args.ocr_scale, args.ocr_padding)
    statuses = DEFAULT_MASKED_STATUSES | {Status.INVALID} if args.mask_invalid else DEFAULT_MASKED_STATUSES
    regional = RegionalConfig(ocr.padding, args.full_interval, args.max_ocr_regions, args.max_ocr_area,
                              config.detection.kernel_size, enabled=not args.full_ocr)
    initial_profile = "performance" if regional.enabled and gpu_python() and find_spec("dxcam") else "custom"
    options = getattr(args, "explicit_profile_options", ())
    override_values = {
        "full_ocr": ("analysis/regional", regional.enabled),
        "sensitive_padding": ("analysis/maskPadding", args.sensitive_padding),
        "mask_invalid": ("analysis/maskInvalid", args.mask_invalid),
        "fps": ("analysis/targetFps", args.fps),
    }
    startup_overrides = dict(override_values[name] for name in options)
    session = CaptureSession(config.target_fps, ocr, MaskPolicy(statuses, args.sensitive_padding), regional, prewarm=True)
    try:
        control = ControlWindow(session, choices, selected_index,
                                regional_enabled=regional.enabled if "full_ocr" not in options else True,
                                motion_enabled=regional.motion, settings=QSettings("SensitiveScreenGuard", "Desktop"),
                                mask_padding=SENSITIVE_DEFAULTS.padding if "sensitive_padding" in options else args.sensitive_padding,
                                mask_invalid=args.mask_invalid and "mask_invalid" not in options,
                                target_fps=DEFAULTS.target_fps if "fps" in options else config.target_fps,
                                initial_profile=initial_profile, startup_overrides=startup_overrides)
        control.show()
        return app.exec()
    finally:
        session.shutdown()
        session.join()
