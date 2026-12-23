"""Proactive OS-level sensitive input detection using Windows UI Automation (UIA)."""
from dataclasses import dataclass
import logging
import re
import sys
import threading

from change_detection import Rectangle
from sensitive import clip
from sensitive_rules import Category

_log = logging.getLogger(__name__)

# UIA ControlTypeIds for interactive text-entry controls (exclude Document viewports).
_UIA_EDIT = 50004
_UIA_DOCUMENT = 50030
_UIA_COMBOBOX = 50003
_TEXT_CONTROL_TYPES = frozenset({_UIA_EDIT, _UIA_COMBOBOX})

_UIA_FIELD_PATTERNS: tuple[tuple[Category, re.Pattern[str]], ...] = (
    (Category.PASSWORD, re.compile(r"(?:şifre|sifre|parola|password|passphrase|passwd|pin\s*kodu)", re.I)),
    (Category.API_KEY, re.compile(r"(?:api[ _-]*key|secret[ _-]*key|access[ _-]*token|client[ _-]*secret|bearer)", re.I)),
    (Category.IBAN, re.compile(r"\biban\b", re.I)),
    (Category.TCKN, re.compile(r"(?:\btckn\b|t\.?\s*c\.?\s*kimlik|kimlik\s*no)", re.I)),
    (Category.CARD, re.compile(r"(?:kart\s*(?:no|numara)|card\s*number|\bcvv\b|\bcvc\b)", re.I)),
)


@dataclass(frozen=True)
class UiaShieldHit:
    bounds: Rectangle
    category: Category
    basis: str


def _clip_screen_rect_to_region(screen_rect: tuple[int, int, int, int], region: Rectangle,
                                padding: int = 4) -> Rectangle | None:
    left, top, right, bottom = screen_rect
    if right <= left or bottom <= top:
        return None
    rx, ry, rw, rh = region
    local = (left - rx, top - ry, right - left, bottom - top)
    return clip(local, (rw, rh), padding)


def classify_uia_element(
    *,
    control_type: int,
    is_password: bool,
    name: str,
    automation_id: str,
    help_text: str,
    screen_rect: tuple[int, int, int, int],
    region: Rectangle,
    padding: int = 4,
) -> UiaShieldHit | None:
    """Classify a UIA element purely from its OS accessibility properties."""
    bounds = _clip_screen_rect_to_region(screen_rect, region, padding=padding)
    if bounds is None:
        return None
    # Ignore degenerate or large container controls (e.g. browser viewport or large editor pane).
    _, _, w, h = bounds
    _, _, rw, rh = region
    if w < 12 or h < 8 or h > max(180, int(rh * 0.25)) or (w * h) > (rw * rh * 0.25):
        return None
    if is_password:
        return UiaShieldHit(bounds, Category.PASSWORD, "uia-password")
    if control_type not in _TEXT_CONTROL_TYPES:
        return None
    metadata = " ".join(part for part in (name, automation_id, help_text) if part).strip()
    if not metadata:
        return None
    for category, pattern in _UIA_FIELD_PATTERNS:
        if pattern.search(metadata):
            return UiaShieldHit(bounds, category, "uia-field")
    return None


class UiaFieldMonitor:
    """Thread-local Windows UI Automation client for sub-millisecond focused field checks."""

    def __init__(self) -> None:
        self._local = threading.local()

    def _client(self):
        if sys.platform != "win32":
            return None
        client = getattr(self._local, "client", None)
        if client is not None:
            return client
        if getattr(self._local, "failed", False):
            return None
        try:
            import comtypes
            import comtypes.client

            try:
                comtypes.CoInitialize()
            except OSError:
                pass
            uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
            client = comtypes.client.CreateObject(
                "{ff48dba4-60ef-4201-aa87-54103eef594e}",
                interface=uia_mod.IUIAutomation,
            )
            self._local.client = client
            return client
        except Exception:
            _log.debug("Windows UI Automation başlatılamadı.", exc_info=True)
            self._local.failed = True
            return None

    def focused_sensitive(
        self,
        region: Rectangle,
        *,
        exclude_hwnds: frozenset[int] = frozenset(),
        padding: int = 4,
    ) -> tuple[UiaShieldHit, ...]:
        client = self._client()
        if client is None:
            return ()
        try:
            element = client.GetFocusedElement()
            if element is None:
                return ()
            hwnd = int(getattr(element, "CurrentNativeWindowHandle", 0) or 0)
            if hwnd and hwnd in exclude_hwnds:
                return ()
            rect = element.CurrentBoundingRectangle
            hit = classify_uia_element(
                control_type=int(element.CurrentControlType),
                is_password=bool(element.CurrentIsPassword),
                name=str(element.CurrentName or ""),
                automation_id=str(element.CurrentAutomationId or ""),
                help_text=str(element.CurrentHelpText or ""),
                screen_rect=(int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)),
                region=region,
                padding=padding,
            )
            return (hit,) if hit is not None else ()
        except Exception:
            _log.debug("UIA odaklanmış kontrol okunamadı.", exc_info=True)
            return ()
