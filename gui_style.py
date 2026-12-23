from pathlib import Path

from sensitive_rules import Category

_ASSETS = Path(__file__).resolve().parent / "assets"

CATEGORY_LABELS = {
    Category.TCKN: "T.C. kimlik numarası",
    Category.CARD: "Kredi ve banka kartı",
    Category.IBAN: "IBAN",
    Category.EMAIL: "E-posta",
    Category.PHONE: "Telefon",
    Category.PASSWORD: "Parola",
    Category.API_KEY: "API anahtarı",
}

PROFILES = {
    "performance": ("Performans", True, False, "DXcam, PaddleOCR GPU ve bölgesel kaydırma takibi."),
    "balanced": ("Dengeli", True, True, "Akıllı giriş alanı tespiti açık."),
    "high": ("Yüksek koruma", False, True, "Akıllı giriş alanı tespiti açık."),
}


def control_style(dark: bool) -> str:
    check_on = (_ASSETS / "check-white.svg").as_posix()
    check_disabled = (_ASSETS / "check-muted.svg").as_posix()
    if dark:
        bg, panel, ink, muted, border, hover = "#151320", "#1f1c2e", "#f4f0fb", "#b6aec7", "#3d3650", "#2f2942"
        accent, accent_hover, selected, alert = "#7350c4", "#8562d6", "#352950", "#b33853"
        notice_bg, notice_ink = "#382a25", "#ffd4ac"
        scroll_handle = "#473e5c"
    else:
        bg, panel, ink, muted, border, hover = "#f3efe8", "#ffffff", "#241e33", "#645a73", "#d8d0de", "#ede6f5"
        accent, accent_hover, selected, alert = "#5e3ba4", "#7049bd", "#e9def7", "#a8324c"
        notice_bg, notice_ink = "#fbecdc", "#78401f"
        scroll_handle = "#c7bdd3"
    return f"""
        QWidget#control {{ background: {bg}; color: {ink}; font-family: "Segoe UI"; font-size: 13px; }}
        QLabel {{ color: {ink}; background: transparent; }}
        QLabel#title {{ color: #f8f2ff; font-size: 19px; font-weight: 700; letter-spacing: -0.5px; padding: 0 4px; }}
        QPushButton#sourceTab {{ min-width: 72px; font-weight: 600; }}
        QPushButton#sourceTab:checked, QPushButton#iconToggle:checked {{ background: {selected}; border-color: {accent}; color: {ink}; }}
        QPushButton#iconToggle {{ min-width: 0px; padding: 4px 6px; font-size: 14px; font-weight: 600; }}
        QLabel#pageTitle {{ font-size: 23px; font-weight: 600; padding-bottom: 2px; }}
        QFrame#header {{ background: #261e38; border-bottom: 1px solid #3c3154; }}
        QLabel#muted {{ color: {muted}; font-size: 12px; }}
        QLabel#eyebrow, QLabel#metricCaption {{ color: {muted}; font-size: 10px; font-weight: 600; letter-spacing: 0.8px; }}
        QLabel#metricValue {{ font-size: 20px; font-weight: 600; }}
        QLabel#emptyPreview {{ color: #bcb4cc; font-size: 15px; background: transparent; }}
        QLabel#unmaskedWarning {{ background: {'rgba(21, 19, 32, 224)' if dark else 'rgba(255, 255, 255, 236)'};
            color: {'#ff9eb0' if dark else '#a8324c'}; font-size: 11px; font-weight: 600; padding: 3px 10px;
            border-radius: 11px; border: 1px solid {'rgba(217, 68, 92, 190)' if dark else 'rgba(168, 50, 76, 150)'}; }}
        QLabel#status {{ color: {ink}; font-size: 12px; font-weight: 600; padding: 0; }}
        QLabel#analysisNotice {{ background: {notice_bg}; color: {notice_ink}; font-size: 12px; padding: 4px 8px;
            border-left: 3px solid {notice_ink}; border-radius: 4px; }}
        QLabel#debugPanel {{ background: {'#14111e' if dark else '#f6f3fa'}; color: {'#cbbdf0' if dark else '#372a57'};
            border: 1px dashed {border}; border-radius: 5px; padding: 5px 8px;
            font-family: "Consolas", "Cascadia Mono", monospace; font-size: 11px; }}
        QLabel#section {{ font-size: 14px; font-weight: 600; }}
        QFrame#monitor, QFrame#protectionCard {{ background: {panel}; border: 1px solid {border}; border-radius: 8px; }}
        QFrame#telemetry {{ border-top: 1px solid {border}; border-bottom: 1px solid {border}; background: transparent; }}
        QWidget#tab, QScrollArea {{ background: {bg}; border: none; }}
        QPushButton, QComboBox, QSpinBox {{ background: {panel}; color: {ink}; border: 1px solid {border};
            border-radius: 5px; padding: 5px 11px; min-height: 20px; }}
        QPushButton:hover, QComboBox:hover, QSpinBox:hover {{ background: {hover}; border-color: {accent}; }}
        QPushButton:focus, QComboBox:focus, QSpinBox:focus {{ border: 2px solid {accent}; padding: 4px 10px; }}
        QComboBox {{ padding-right: 26px; }}
        QComboBox::drop-down {{ border: none; width: 22px; }}
        QComboBox QAbstractItemView {{ background: {panel}; color: {ink}; selection-background-color: {selected};
            selection-color: {ink}; border: 1px solid {border}; border-radius: 5px; outline: 0; padding: 3px; }}
        QPushButton#primary {{ background: {accent}; color: #ffffff; font-weight: 600; border-color: {accent}; }}
        QPushButton#primary:hover {{ background: {accent_hover}; border-color: {accent_hover}; }}
        QPushButton#quiet {{ color: {muted}; border-color: transparent; background: transparent; padding: 4px 9px; }}
        QPushButton#quiet:hover {{ background: {hover}; color: {ink}; }}
        QPushButton#navigation {{ background: transparent; color: #dcd2ed; border: 1px solid transparent; border-radius: 5px;
            padding: 6px 7px; font-size: 13px; font-weight: 600; }}
        QPushButton#navigation:hover {{ background: #382d50; color: #ffffff; }}
        QPushButton#navigation:checked {{ color: #ffffff; background: #4b3872; }}
        QPushButton#navigation:focus {{ border-color: #ceb4ff; }}
        QPushButton#panic {{ background: {alert}; color: #ffffff; font-weight: 600; border-color: {alert}; }}
        QPushButton#panic:hover {{ background: #962b44; border-color: #962b44; }}
        QPushButton:disabled, QPushButton#primary:disabled, QComboBox:disabled, QSpinBox:disabled {{
            background: {bg}; color: {muted}; border-color: {border}; }}
        QCheckBox {{ color: {ink}; spacing: 8px; padding: 2px 0; }}
        QCheckBox:disabled {{ color: {muted}; }}
        QCheckBox::indicator {{ width: 16px; height: 16px; border: 1.5px solid {muted};
            border-radius: 4px; background: {panel}; }}
        QCheckBox::indicator:hover {{ border-color: {accent}; }}
        QCheckBox::indicator:checked {{ border-color: {accent}; background: {accent}; image: url("{check_on}"); }}
        QCheckBox::indicator:checked:hover {{ border-color: {accent_hover}; background: {accent_hover};
            image: url("{check_on}"); }}
        QCheckBox::indicator:disabled {{ border-color: {border}; background: {bg}; }}
        QCheckBox::indicator:checked:disabled {{ border-color: {border}; background: {selected};
            image: url("{check_disabled}"); }}
        QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
        QScrollBar::handle:vertical {{ background: {scroll_handle}; border-radius: 4px; min-height: 28px; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 2px; }}
        QScrollBar::handle:horizontal {{ background: {scroll_handle}; border-radius: 4px; min-width: 28px; }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
        QToolTip {{ background: {panel}; color: {ink}; border: 1px solid {border}; border-radius: 4px; padding: 6px 8px; }}
    """
