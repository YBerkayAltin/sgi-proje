from argparse import Namespace
from datetime import datetime, timedelta
from importlib.util import find_spec
from time import perf_counter

from mss import MSS, ScreenShotError
from PySide6.QtCore import QEvent, QSettings, QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QCloseEvent, QIcon, QPainter
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFormLayout, QFrame, QHBoxLayout, QLabel,
                               QPushButton, QScrollArea, QSpinBox, QStyle, QTabWidget, QVBoxLayout, QWidget)

from capture import select_monitor
from capture_session import CaptureSession, SourceChoice, resolve_source, share_overlaps
from config import SENSITIVE_DEFAULTS, AppConfig, OcrConfig
from gui_style import CATEGORY_LABELS, PROFILES, control_style
from gui_tools import PANIC_KEYS, PANIC_KEY_CHOICES, MaskPreview, PanicShortcut, RegionPicker, physical_box, qt_screen
from masking import DEFAULT_MASKED_STATUSES, MaskPolicy
from ocr_worker import gpu_python
from regional import RegionalConfig
from safe_frame import FrameState
from sensitive_rules import Category, Status
from share_window import ShareWindow

CONTROL_TITLE = "SensitiveScreenGuard - Kontrol"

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
    "failed": "Yakalama oturumu sona erdi",
}

OCR_LABELS = {"cpu": "PaddleOCR CPU", "gpu": "PaddleOCR GPU", "auto": "PaddleOCR otomatik",
              "rapid": "RapidOCR GPU (CUDA, deneysel)"}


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
                 initial_profile: str = "custom"):
        super().__init__()
        self.setObjectName("control")
        self.setWindowTitle(CONTROL_TITLE)
        self.setMinimumSize(610, 530)
        self.resize(770, 715)
        self.session = session
        self.settings = settings
        self.initial_profile = initial_profile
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

        self.source = QComboBox()
        self.source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.source.setMinimumContentsLength(24)
        for name, choice in choices:
            self.source.addItem(name, choice)
        self.source.setCurrentIndex(selected)
        self.source.currentIndexChanged.connect(self._source_changed)
        self.ocr_mode = QComboBox()
        self.ocr_mode.addItem("Bölgesel (gerektiğinde tam)", True)
        self.ocr_mode.addItem("Tam tarama", False)
        self.ocr_mode.setCurrentIndex(0 if regional_enabled else 1)
        self.ocr_mode.currentIndexChanged.connect(self._mode_changed)
        self.motion = QCheckBox("Kaydırma takibini etkinleştir")
        self.motion.setChecked(motion_enabled)
        self.motion.setEnabled(regional_enabled)
        self.motion.toggled.connect(self._motion_changed)
        self.visual = QCheckBox("Görsel hassas veri tespiti (deneysel)")
        self.visual.toggled.connect(lambda enabled: self._toggle_analysis(self.session.set_visual, enabled))
        self.smart_fields = QCheckBox("Akıllı giriş alanı tespiti (deneysel)")
        self.smart_fields.toggled.connect(lambda enabled: self._toggle_analysis(self.session.set_smart_fields, enabled))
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
        self.open_button = button("Paylaşım penceresini aç", self.open_share)
        self.close_button = button("Paylaşım penceresini kapat", self.share.close)
        self.mask_list = QComboBox()
        self.mask_list.setAccessibleName("Manuel maskeler")
        self.mask_list.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.mask_list.setMinimumContentsLength(14)
        self.add_mask = button("Maske ekle", lambda: self._arm_mask(-1))
        self.edit_mask = button("Düzenle", lambda: self._arm_mask(self.mask_list.currentIndex()))
        self.remove_mask = button("Kaldır", self._remove_mask)
        self.clear_masks = button("Tümünü temizle", lambda: self._commit_masks(()))
        self.buttons = (self.start_button, self.pause_button, self.stop_button, self.panic_button,
                        self.region_button, self.open_button, self.close_button, self.add_mask,
                        self.edit_mask, self.remove_mask, self.clear_masks)
        self.profile = QComboBox()
        self.profile.addItem("Özel", "custom")
        for key, (name, *_) in PROFILES.items():
            self.profile.addItem(name, key)
        self.profile_note = label("", "muted")
        self.theme = QComboBox()
        self.theme.addItem("Açık", "light")
        self.theme.addItem("Koyu", "dark")
        self.preview_enabled = QCheckBox("Canlı önizlemeyi göster")
        self.preview_enabled.setChecked(True)
        self.mask_padding = QSpinBox()
        self.mask_padding.setRange(0, max(400, mask_padding))
        self.mask_padding.setSuffix(" px")
        self.mask_padding.setValue(mask_padding)
        self.mask_invalid = QCheckBox("Doğrulama kontrolünü geçemeyen tespitleri de maskele")
        self.mask_invalid.setChecked(mask_invalid)
        self.target_fps = QSpinBox()
        self.target_fps.setRange(1, max(120, target_fps))
        self.target_fps.setValue(target_fps)
        self.preview = MaskPreview()
        self.preview.setMinimumHeight(140)
        self.preview.setAccessibleName("Onaylı kare önizlemesi")
        self.preview_note = label("", "muted")
        self.categories = {key: QCheckBox(name) for key, name in CATEGORY_LABELS.items()}
        for check in self.categories.values():
            check.setChecked(True)
            check.toggled.connect(self._category_changed)

        self.status = label("", "status")
        self.safety_notice = label("OCR bazı hassas verileri kaçırabilir. Paylaşmadan önce maskeleri kontrol edin.", "muted")
        self.ocr_time = QLabel()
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
        self.visual_time = QLabel()
        self.last_approved = QLabel()
        self.finding_count = QLabel()
        self.motion_status = QLabel()
        self.last_error = QLabel()
        source_label = QLabel("Ekran kaynağı")
        source_label.setBuddy(self.source)
        source_row = QFormLayout()
        source_row.addRow("OCR modu", self.ocr_mode)
        source_row.addRow(self.motion)
        source_row.addRow(self.visual)
        source_row.addRow(self.smart_fields)
        source_row.addRow("OCR aygıtı", self.ocr_engine)
        source_row.addRow("Yakalama yöntemi", self.capture_backend)
        source_row.addRow("MSS hedef FPS", self.target_fps)
        source_row.addRow("Maske güvenlik payı", self.mask_padding)
        source_row.addRow(self.mask_invalid)
        stats = QFormLayout()
        stats.addRow("Yakalama durumu", self.capture_status)
        stats.addRow("Etkin yakalama yöntemi", self.active_capture)
        stats.addRow("Etkin OCR aygıtı", self.active_ocr)
        stats.addRow("OCR modeli", self.model_status)
        stats.addRow("Kullanılan GPU", self.gpu_name)
        stats.addRow("Son OCR süresi", self.ocr_time)
        stats.addRow("Görsel model işlem süresi", self.visual_time)
        stats.addRow("Yakalama FPS", self.capture_fps)
        stats.addRow("Farklı yakalanan kare FPS", self.distinct_fps)
        stats.addRow("Farklı onaylı paylaşım FPS", self.approved_fps)
        stats.addRow("Son iki onay aralığı", self.update_rate)
        stats.addRow("Görüntü yaşı", self.image_age)
        stats.addRow("Son onaylı karenin yaşı", self.approval_age)
        stats.addRow("Son onay saati", self.last_approved)
        stats.addRow("Son hassas tespitler", self.finding_count)
        stats.addRow("Son kare hareket takibi", self.motion_status)
        stats.addRow("Son hata", self.last_error)
        stats.addRow("Uçtan uca ve gösterim beklemesi", self.display_latency)

        self.tabs = QTabWidget()
        overview = self._tab("Genel bakış")
        overview.addWidget(self.status)
        source = QFormLayout()
        source.addRow(source_label, row(self.source, self.region_button))
        source.addRow("Koruma profili", self.profile)
        source.addRow("", self.profile_note)
        overview.addLayout(source)
        overview.addLayout(row(self.start_button, self.pause_button, self.stop_button, self.panic_button))
        overview.addLayout(row(self.open_button, self.close_button))
        card = QFrame()
        card.setObjectName("card")
        preview = QVBoxLayout(card)
        preview.setContentsMargins(12, 10, 12, 10)
        preview.addWidget(label("Onaylı görüntü", "section"))
        preview.addWidget(self.preview, 1)
        preview.addWidget(self.preview_note)
        preview.addLayout(row(self.mask_list, self.add_mask, self.edit_mask, self.remove_mask, self.clear_masks))
        overview.addWidget(card, 1)
        overview.addWidget(self.safety_notice)
        protection = self._tab("Koruma")
        protection.addWidget(label("Otomatik maskeleme kategorileri", "section"))
        protection.addWidget(label("Devre dışı bıraktığınız kategorideki bilgiler paylaşımda görünebilir.", "muted"))
        for check in self.categories.values():
            protection.addWidget(check)
        protection.addStretch()
        advanced = self._tab("Gelişmiş ayarlar")
        advanced.addWidget(label("Yakalama ve analiz", "section"))
        advanced.addLayout(source_row)
        advanced.addWidget(label("Görünüm ve tercihler", "section"))
        appearance = QFormLayout()
        appearance.addRow("Tema", self.theme)
        appearance.addRow(self.preview_enabled)
        self.shortcut = None
        self.shortcut_keys = QComboBox()
        self.shortcut_keys.addItems(PANIC_KEY_CHOICES)
        self.shortcut_scope = QLabel()
        appearance.addRow("Acil karartma kısayolu", self.shortcut_keys)
        appearance.addRow("", self.shortcut_scope)
        advanced.addLayout(appearance)
        advanced.addWidget(button("Varsayılan ayarlara dön", self._restore_defaults),
                           alignment=Qt.AlignmentFlag.AlignLeft)
        advanced.addStretch()
        performance = self._tab("Performans")
        performance.addLayout(stats)
        performance.addStretch()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(19, 15, 19, 17)
        layout.setSpacing(11)
        layout.addWidget(label("SensitiveScreenGuard", "title"))
        layout.addWidget(self.tabs, 1)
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
        self._presentation_timer.setInterval(25)
        self._presentation_timer.timeout.connect(self._present_share)
        self._presentation_timer.start()
        self.refresh()

    def _tab(self, title):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        page = QWidget()
        page.setObjectName("tab")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(9)
        scroll.setWidget(page)
        self.tabs.addTab(scroll, title)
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
        with QSignalBlocker(self.source):
            self.source.clear()
            for name, choice in choices:
                self.source.addItem(name, choice)
            self.source.setCurrentIndex(self.source.findData(current))
        if self.running and self.source.currentData() is None:
            self.pause_capture()
        self._source_changed()

    def _apply_theme(self):
        dark = self.theme.currentData() == "dark"
        self.setStyleSheet(control_style(dark))
        for control, symbol in ((self.start_button, QStyle.StandardPixmap.SP_MediaPlay),
                                (self.pause_button, QStyle.StandardPixmap.SP_MediaPause),
                                (self.stop_button, QStyle.StandardPixmap.SP_MediaStop)):
            pixmap = self.style().standardIcon(symbol).pixmap(16, 16)
            painter = QPainter(pixmap)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            painter.fillRect(pixmap.rect(), QColor("#f2f6ff" if dark or control is self.start_button else "#243555"))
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
        self.profile_note.setText(preset[-1] if preset else "Yakalama ve koruma seçeneklerini ayrı ayrı belirleyin.")

    def _use_custom(self):
        with QSignalBlocker(self.profile):
            self.profile.setCurrentIndex(0)
        self._update_profile_note()

    def _set_preferences(self, profile, backend, engine, regional, motion, visual, fields, categories):
        for box, value in ((self.profile, profile), (self.capture_backend, backend), (self.ocr_engine, engine),
                           (self.ocr_mode, regional)):
            index = box.findData(value)
            if index >= 0:
                with QSignalBlocker(box):
                    box.setCurrentIndex(index)
        for check, enabled in ((self.motion, motion), (self.visual, visual), (self.smart_fields, fields),
                               *((check, key in categories) for key, check in self.categories.items())):
            with QSignalBlocker(check):
                check.setChecked(enabled)
        self.motion.setEnabled(regional)
        self._update_profile_note()
        self._discard_edit()
        self.session.apply_profile(self.capture_backend.currentData(), self.ocr_engine.currentData(), motion, visual,
                                   fields, regional, self._selected_categories())

    def _load_settings(self):
        prefs = self.settings
        if prefs is None:
            return
        self.theme.setCurrentIndex(1 if prefs.value("ui/theme", "light", str) == "dark" else 0)
        size = prefs.value("ui/size", QSize())
        if isinstance(size, QSize) and size.isValid():
            self.resize(size.boundedTo(self.screen().availableGeometry().size()))
        self.preview_enabled.setChecked(prefs.value("ui/preview", True, bool))
        keys = prefs.value("ui/panicShortcut", PANIC_KEYS, str)
        if keys in PANIC_KEY_CHOICES:
            self.shortcut_keys.setCurrentText(keys)
        padding, invalid, fps = self.mask_defaults
        self._set_mask_options(prefs.value("analysis/maskPadding", padding, int),
                               prefs.value("analysis/maskInvalid", invalid, bool),
                               prefs.value("analysis/targetFps", fps, int))
        profile = prefs.value("protection/profile", self.initial_profile, str)
        if profile in PROFILES:
            self._profile_changed(self.profile.findData(profile))
            return
        stored = prefs.value("protection/categories", "|".join(Category), str).split("|")
        self._set_preferences("custom", prefs.value("engines/capture", "mss", str),
                              prefs.value("engines/ocr", "cpu", str),
                              prefs.value("analysis/regional", self.defaults[0], bool),
                              prefs.value("analysis/motion", self.defaults[1], bool),
                              prefs.value("analysis/visual", False, bool),
                              prefs.value("analysis/fields", False, bool),
                              frozenset(category for category in Category if category.value in stored))

    def _save_settings(self):
        if self.settings is None:
            return
        values = {
            "ui/theme": self.theme.currentData(), "ui/size": self.size(), "ui/preview": self.preview_enabled.isChecked(),
            "ui/panicShortcut": self.shortcut_keys.currentText(),
            "protection/profile": self.profile.currentData(),
            "protection/categories": "|".join(category for category in Category if self.categories[category].isChecked()),
            "engines/capture": self.capture_backend.currentData(), "engines/ocr": self.ocr_engine.currentData(),
            "analysis/regional": self.ocr_mode.currentData(), "analysis/motion": self.motion.isChecked(),
            "analysis/visual": self.visual.isChecked(), "analysis/fields": self.smart_fields.isChecked(),
            "analysis/maskPadding": self.mask_padding.value(), "analysis/maskInvalid": self.mask_invalid.isChecked(),
            "analysis/targetFps": self.target_fps.value(),
        }
        for key, value in values.items():
            self.settings.setValue(key, value)
        self.settings.sync()

    def _restore_defaults(self):
        if self.initial_profile in PROFILES:
            self._profile_changed(self.profile.findData(self.initial_profile))
        else:
            self._set_preferences("custom", "mss", "cpu", *self.defaults, False, False, frozenset(Category))
        self._set_mask_options(*self.mask_defaults)
        self.theme.setCurrentIndex(0)
        self.preview_enabled.setChecked(True)
        self.shortcut_keys.setCurrentText(PANIC_KEYS)
        self.resize(770, 715)
        self.refresh()
        self._save_settings()

    def _profile_changed(self, index):
        profile = self.profile.itemData(index)
        if profile in PROFILES:
            _, motion, visual, fields, _ = PROFILES[profile]
            self._set_preferences(profile, "dxcam", "gpu", True, motion, visual, fields, frozenset(Category))
        self._update_profile_note()
        if hasattr(self, "_timer"):
            self.refresh()

    def _category_changed(self):
        self._use_custom()
        self._discard_edit()
        self.session.set_categories(self._selected_categories())
        self.refresh()

    def _set_mask_options(self, padding, invalid, fps):
        with QSignalBlocker(self.mask_padding), QSignalBlocker(self.mask_invalid), QSignalBlocker(self.target_fps):
            self.mask_padding.setValue(padding)
            self.mask_invalid.setChecked(invalid)
            self.target_fps.setValue(fps)
        self.session.set_mask_options(self.mask_padding.value(), self.mask_invalid.isChecked())
        self.session.set_target_fps(self.target_fps.value())

    def _mask_options_changed(self, *_):
        self._discard_edit()
        self.session.set_mask_options(self.mask_padding.value(), self.mask_invalid.isChecked())
        self.refresh()

    def _target_fps_changed(self, fps):
        self.session.set_target_fps(fps)

    def start_capture(self) -> None:
        if self.closing or self._picker is not None or self.source.currentData() is None:
            return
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
        self.session.suspend(blackout=True)
        self.hold = "panic"
        self._discard_edit()
        self._blank_preview()
        self.share.present(None)
        if self._picker is not None:
            self._picker.close()
        self.refresh()

    def _discard_edit(self):
        self._editor_output = None
        self._edit_index = None
        self.preview.arm(False)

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
        self.refresh()

    def _pick_region(self):
        choice = self.source.currentData()
        if choice is None or self._picker is not None:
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
        if not self._manual:
            self.mask_list.addItem("Manuel maske yok")

    def _blank_preview(self):
        self.preview.present(None)
        if self._preview_registered:
            self.session.set_preview_window(None)
            self._preview_registered = False

    def _render_preview(self, view):
        selected = self.tabs.currentIndex() == 0 and self.preview_enabled.isChecked()
        output = (self._editor_output or view.output) if self.hold == "paused" else view.output
        has_frame = output is not None and output.frame_id is not None and view.source is not None and self.hold != "panic"
        live = self.hold is None and self.running
        try:
            overlap = live and has_frame and share_overlaps(int(self.winId()), view.source.region)
        except (AttributeError, OSError):
            overlap = True
        allowed = selected and self.isVisible() and not self.isMinimized() and has_frame and not overlap
        self.preview.setVisible(selected)
        if allowed:
            if not self._preview_registered:
                self.session.set_preview_window(int(self.winId()))
                self._preview_registered = True
            self.preview.present(output)
        else:
            self._blank_preview()
        if self._edit_index is not None:
            note = "Alanı önizleme üzerinde sürükleyin. Paylaşım için Devam et düğmesini kullanın."
        elif not self.preview_enabled.isChecked():
            note = "Önizleme kapalı. Gelişmiş ayarlardan açabilirsiniz."
        elif self.hold == "panic":
            note = "Devam et düğmesine kadar paylaşım siyah kalır."
        elif overlap:
            note = "Canlı önizleme için kontrol penceresini yakalama alanı dışına taşıyın."
        elif self.hold == "paused":
            note = "Duraklatıldı. Devam et düğmesi yakalamayı yeniden başlatır."
        else:
            note = "Yalnızca onaylı kareler gösterilir." if has_frame else "Onaylı kare bekleniyor."
        self.preview_note.setText(note)
        editable = has_frame and selected and self.running
        self.add_mask.setEnabled(editable)
        self.edit_mask.setEnabled(editable and bool(self._manual))
        for control in (self.mask_list, self.remove_mask, self.clear_masks):
            control.setEnabled(bool(self._manual) and self.hold != "panic")

    def _mode_changed(self) -> None:
        self._use_custom()
        self._discard_edit()
        self.share.present(None)
        self.session.set_regional(self.ocr_mode.currentData())
        self.motion.setEnabled(self.ocr_mode.currentData())
        self.refresh()

    def _motion_changed(self, enabled: bool) -> None:
        self._toggle_analysis(self.session.set_motion, enabled)

    def _toggle_analysis(self, setter, enabled):
        self._use_custom()
        setter(enabled)
        self.refresh()

    def _engine_changed(self) -> None:
        self._use_custom()
        self.session.set_ocr_device(self.ocr_engine.currentData())
        self.refresh()

    def _backend_changed(self) -> None:
        self._use_custom()
        self.session.set_capture_backend(self.capture_backend.currentData())
        self.refresh()

    def open_share(self) -> None:
        if self.closing:
            return
        if not self.positioned:
            screens = QApplication.screens()
            choice = self.source.currentData()
            target = self.screen()
            if choice is not None and not (choice.left_half or choice.crop) and len(screens) > 1:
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

    def _sync_share_window(self) -> None:
        visible = self.share.isVisible() and not self.share.isMinimized()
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
            self.share.present(None if self.hold == "panic" else self.session.snapshot().output)

    def refresh(self) -> None:
        if self.closing:
            if not self.session.is_alive():
                self.close()
            return
        self._sync_share_window()
        view = self.session.snapshot()
        if view.source != self._manual_source:
            self._manual_source, self._manual = view.source, ()
            self._discard_edit()
            self._update_mask_list()
        output = None if self.hold == "panic" else view.output
        metrics = output.metrics if output else None
        self.share.present(output)
        self._render_preview(view)
        if view.status == "running" and output:
            state = STATES[output.state]
            if view.model_state in ("loading", "preparing") and output.frame_id is None:
                state = STATUS["preparing"]
            if output.failure:
                state += f" ({output.failure})"
            if output.frame_id is not None and self.running and output.state != FrameState.PROCESSED:
                age = perf_counter() - output.published_at if output.published_at is not None else 0
                state += (f" · Son onaylı kare {age:.0f} sn önce alındı" if age >= 3
                          else " · Son onaylı kare gösteriliyor")
        else:
            state = STATUS.get(view.status, "Kaynak hazırlanıyor")
        if view.status == "blocked":
            state += (" Son onaylı kare sabit tutuluyor." if output and output.frame_id is not None
                      else " Paylaşım penceresi ilk onaya kadar siyah.")
        if self.hold == "paused":
            state = "Duraklatıldı · Son onaylı kare sabit" if output else "Duraklatıldı · Paylaşım siyah"
        elif self.hold == "panic":
            state = STATUS["panic"]
        self.status.setText(state)
        self.capture_status.setText("Yakalanıyor" if view.status == "running" else STATUS.get(view.status, "—"))
        self.active_capture.setText("MSS · DXcam kullanılamadı" if view.capture_fallback else
                                    "DXcam (DXGI)" if view.capture_backend == "dxcam" else "MSS")
        label = OCR_LABELS[view.ocr_device]
        if view.ocr_fallback:
            label += " · GPU kullanılamadı"
        elif view.status == "preparing":
            label += " hazırlanıyor"
        elif view.status in ("starting", "stopped"):
            label = "—"
        self.active_ocr.setText(label)
        self.model_status.setText({"preparing": "GPU hazırlanıyor", "loading": "OCR modeli yükleniyor",
                                   "ready": "OCR hazır", "unavailable": "OCR kullanılamıyor"}
                                  .get(view.model_state, "—"))
        self.gpu_name.setText(view.gpu_name or "—")
        mode = "Bölgesel" if metrics and metrics.mode == "regional" else "Tam"
        latency = (f"{mode} · {metrics.ocr_ms / 1000:.2f} sn" if metrics and metrics.times
                   else f"{metrics.ocr_ms / 1000:.2f} sn" if metrics else "—")
        self.ocr_time.setText(latency)
        self.visual_time.setText(f"{metrics.visual_ms:.0f} ms" if metrics and self.visual.isChecked() else "—")
        self.capture_fps.setText(f"{view.capture_fps:.1f} FPS" if view.capture_fps is not None else "—")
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
        if not self.motion.isChecked() or not self.ocr_mode.currentData():
            self.motion_status.setText("Kapalı")
        elif metrics and output.state == FrameState.PROCESSED:
            self.motion_status.setText(f"{metrics.reused_pixels:,} px yeniden kullanıldı · "
                                       f"{metrics.ocr_pixels:,} px OCR")
        else:
            self.motion_status.setText("Onay bekleniyor")
        self.last_error.setText({"kaynak": "Kaynak kullanılamıyor", "yakalama": "Ekran yakalanamadı",
                                 "oturum": "Yakalama oturumu sona erdi", "OCR": "OCR işi başarısız",
                                 "tespit": "Hassas veri analizi başarısız", "maskeleme": "Maskeleme başarısız",
                                 "Hassas alan kapsamı": "Önceki hassas alan doğrulanamadı",
                                 "Hassas değer konumu": "Hassas değerin satır içindeki konumu doğrulanamadı",
                                 "Görsel tespit": "Görsel model sonucu doğrulanamadı"}
                                .get(view.last_error, "—"))
        painted = self.share.painted_at if self.share.isVisible() else None
        self.display_latency.setText(f"{(painted - output.captured_at) * 1000:.0f} ms · "
                                     f"{(painted - output.published_at) * 1000:.0f} ms"
                                     if painted is not None and output and output.captured_at is not None
                                     and output.published_at is not None and painted >= output.published_at else "—")
        self.start_button.setText("Devam et" if self.hold else "Başlat")
        self.start_button.setEnabled((not self.running or self.hold is not None) and self._picker is None
                                     and self.source.currentData() is not None
                                     and self.session.is_alive())
        self.pause_button.setEnabled(self.running and self.hold is None)
        self.stop_button.setEnabled(self.running or self.hold is not None)

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.closing:
            self.closing = True
            self._presentation_timer.stop()
            self.shortcut.close()
            self._save_settings()
            if self._picker is not None:
                self._picker.close()
            self._discard_edit()
            self._blank_preview()
            self.share.present(None)
            self.share.close()
            self.session.shutdown()
            self.status.setText("Kapatılıyor. Yakalama ve OCR kaynakları serbest bırakılıyor.")
            self.source.setEnabled(False)
            self.ocr_mode.setEnabled(False)
            self.motion.setEnabled(False)
            self.visual.setEnabled(False)
            self.smart_fields.setEnabled(False)
            self.ocr_engine.setEnabled(False)
            self.capture_backend.setEnabled(False)
            self.profile.setEnabled(False)
            self.shortcut_keys.setEnabled(False)
            self.mask_padding.setEnabled(False)
            self.mask_invalid.setEnabled(False)
            self.target_fps.setEnabled(False)
            for control in (*self.buttons, *self.categories.values()):
                control.setEnabled(False)
            self.tabs.setCurrentIndex(0)
        if self.session.is_alive():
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
    session = CaptureSession(config.target_fps, ocr, MaskPolicy(statuses, args.sensitive_padding), regional, prewarm=True)
    try:
        control = ControlWindow(session, choices, selected_index, regional_enabled=regional.enabled,
                                motion_enabled=regional.motion, settings=QSettings("SensitiveScreenGuard", "Desktop"),
                                mask_padding=args.sensitive_padding, mask_invalid=args.mask_invalid,
                                target_fps=config.target_fps, initial_profile=initial_profile)
        control.show()
        return app.exec()
    finally:
        session.shutdown()
        session.join()
