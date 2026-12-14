from sensitive_rules import Category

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
    "performance": ("Performans", True, False, False, "DXcam, PaddleOCR GPU ve bölgesel kaydırma takibi."),
    "balanced": ("Dengeli", True, False, True, "Akıllı giriş alanı tespiti açık (deneysel)."),
    "high": ("Yüksek koruma", False, True, True, "Görsel tespit ve akıllı giriş alanı tespiti açık (deneysel)."),
}


def control_style(dark: bool) -> str:
    if dark:
        bg, panel, ink, muted, border, hover = "#171522", "#211e30", "#f3effa", "#bcb4cc", "#453d57", "#322a45"
        accent, selected, alert = "#6847b6", "#3a2d55", "#9e354d"
        notice_bg, notice_ink = "#382a25", "#ffd4ac"
    else:
        bg, panel, ink, muted, border, hover = "#f4f0e9", "#fffcf8", "#262035", "#62586d", "#dcd4e0", "#eee6f6"
        accent, selected, alert = "#5e3ba4", "#e9def7", "#9e354d"
        notice_bg, notice_ink = "#fbecdc", "#78401f"
    return f"""
        QWidget#control {{ background: {bg}; color: {ink}; font-family: "Segoe UI"; font-size: 13px; }}
        QLabel {{ color: {ink}; background: transparent; }}
        QLabel#title {{ color: #f8f2ff; font-size: 28px; font-weight: 700; letter-spacing: -1px; }}
        QLabel#pageTitle {{ font-size: 26px; font-weight: 600; }}
        QFrame#header {{ background: #282039; }}
        QLabel#muted {{ color: {muted}; }}
        QLabel#eyebrow, QLabel#metricCaption {{ color: {muted}; font-size: 10px; font-weight: 600; letter-spacing: 1px; }}
        QLabel#metricValue {{ font-size: 21px; font-weight: 600; }}
        QLabel#emptyPreview {{ color: #bcb4cc; font-size: 15px; background: transparent; }}
        QLabel#status {{ color: {ink}; font-weight: 600; padding: 2px 0; }}
        QLabel#analysisNotice {{ background: {notice_bg}; color: {notice_ink}; padding: 10px; border-left: 3px solid {notice_ink}; }}
        QLabel#section {{ font-size: 15px; font-weight: 600; }}
        QFrame#monitor {{ background: {panel}; border: 1px solid {border}; border-radius: 4px; }}
        QFrame#telemetry {{ border-top: 1px solid {border}; border-bottom: 1px solid {border}; background: transparent; }}
        QWidget#tab, QScrollArea {{ background: {bg}; border: none; }}
        QPushButton, QComboBox, QSpinBox {{ background: {panel}; color: {ink}; border: 1px solid {border};
            border-radius: 3px; padding: 3px 8px; min-height: 18px; }}
        QPushButton:hover, QComboBox:hover, QSpinBox:hover {{ background: {hover}; }}
        QPushButton:focus, QComboBox:focus, QSpinBox:focus {{ border: 2px solid {accent}; padding: 2px 7px; }}
        QComboBox {{ padding-right: 24px; }}
        QComboBox:focus {{ padding-right: 23px; }}
        QComboBox QAbstractItemView {{ background: {panel}; color: {ink}; selection-background-color: {selected};
            selection-color: {ink}; border: 1px solid {border}; }}
        QPushButton#primary {{ background: {accent}; color: white; font-weight: 600; border-color: {accent}; }}
        QPushButton#primary:hover {{ background: #7350bd; }}
        QPushButton#quiet {{ color: {muted}; border-color: transparent; background: transparent; }}
        QPushButton#quiet:hover {{ background: {hover}; color: {ink}; }}
        QPushButton#navigation {{ background: transparent; color: #ded5ed; border-color: transparent; }}
        QPushButton#navigation:hover {{ background: #3b3052; }}
        QPushButton#navigation:checked {{ color: #fdf9ff; background: #493761; border-bottom: 2px solid #ceb4ff; }}
        QPushButton#navigation:focus {{ border-color: #ceb4ff; }}
        QPushButton#panic {{ background: {alert}; color: white; font-weight: 600; border-color: {alert}; }}
        QPushButton#panic:hover {{ background: #86283f; }}
        QPushButton:disabled, QPushButton#primary:disabled, QComboBox:disabled, QSpinBox:disabled {{
            background: {bg}; color: {muted}; border-color: {border}; }}
        QCheckBox {{ color: {ink}; spacing: 8px; }}
        QCheckBox:disabled {{ color: {muted}; }}
        QCheckBox::indicator {{ width: 13px; height: 13px; border: 2px solid {muted};
            border-radius: 3px; background: {panel}; }}
        QCheckBox::indicator:checked {{ border-color: {accent}; background: #ceb4ff; }}
        QCheckBox::indicator:hover, QCheckBox::indicator:focus {{ border-color: {ink}; }}
        QCheckBox::indicator:disabled {{ border-color: {border}; background: {bg}; }}
        QCheckBox::indicator:checked:disabled {{ background: {selected}; }}
        QToolTip {{ background: {panel}; color: {ink}; border: 1px solid {border}; padding: 6px; }}
    """
