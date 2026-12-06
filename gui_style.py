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
        bg, panel, ink, muted, border, hover = "#101723", "#192333", "#edf3fb", "#b5c3d5", "#3a4b63", "#293950"
        accent, selected, alert = "#345fda", "#213d78", "#a93842"
    else:
        bg, panel, ink, muted, border, hover = "#edf2f8", "#ffffff", "#18283f", "#4e6078", "#cbd6e4", "#e5edf9"
        accent, selected, alert = "#2d54c5", "#dce7ff", "#b42c3b"
    return f"""
        QWidget#control {{ background: {bg}; color: {ink}; font-family: "Segoe UI"; font-size: 13px; }}
        QLabel {{ color: {ink}; background: transparent; }}
        QLabel#title {{ font-size: 25px; font-weight: 700; }}
        QLabel#muted {{ color: {muted}; }}
        QLabel#status {{ background: {selected}; border-radius: 6px; padding: 9px 12px; font-weight: 600; }}
        QLabel#section {{ font-size: 15px; font-weight: 700; }}
        QFrame#card {{ background: {panel}; border: 1px solid {border}; border-radius: 9px; }}
        QTabWidget::pane {{ background: {panel}; border: 1px solid {border}; border-radius: 8px; }}
        QWidget#tab, QScrollArea {{ background: {panel}; border: none; }}
        QTabBar::tab {{ background: {bg}; color: {muted}; padding: 9px 13px; margin-right: 3px; }}
        QTabBar::tab:selected {{ background: {panel}; color: {ink}; font-weight: 700;
            border-bottom: 2px solid {accent}; }}
        QPushButton, QComboBox, QSpinBox {{ background: {panel}; color: {ink}; border: 1px solid {border};
            border-radius: 6px; padding: 6px 10px; min-height: 18px; }}
        QPushButton:hover, QComboBox:hover, QSpinBox:hover {{ background: {hover}; }}
        QPushButton:focus, QComboBox:focus, QSpinBox:focus {{ border: 2px solid {accent}; padding: 5px 9px; }}
        QComboBox {{ padding-right: 24px; }}
        QComboBox:focus {{ padding-right: 23px; }}
        QComboBox QAbstractItemView {{ background: {panel}; color: {ink}; selection-background-color: {selected};
            selection-color: {ink}; border: 1px solid {border}; }}
        QPushButton#primary {{ background: {accent}; color: white; font-weight: 600; border-color: {accent}; }}
        QPushButton#primary:hover {{ background: #2448ad; }}
        QPushButton#panic {{ background: {alert}; color: white; font-weight: 600; border-color: {alert}; }}
        QPushButton#panic:hover {{ background: #872832; }}
        QPushButton:disabled, QPushButton#primary:disabled, QComboBox:disabled, QSpinBox:disabled {{
            background: {bg}; color: {muted}; border-color: {border}; }}
        QCheckBox {{ color: {ink}; spacing: 8px; }}
        QCheckBox:disabled {{ color: {muted}; }}
    """
