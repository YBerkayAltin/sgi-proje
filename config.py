from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class DetectionConfig:
    pixel_threshold: int = 20
    min_area: int = 64
    kernel_size: int = 5
    analysis_scale: float = 0.5
    close_gaps: bool = True

    def __post_init__(self) -> None:
        if not 0 <= self.pixel_threshold <= 255:
            raise ValueError("Piksel eşik değeri 0 ile 255 arasında olmalı.")
        if self.min_area < 1:
            raise ValueError("Minimum değişim alanı pozitif olmalı.")
        if self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ValueError("Morfolojik çekirdek boyutu pozitif ve tek olmalı.")
        if not 0 < self.analysis_scale <= 1:
            raise ValueError("Analiz ölçeği 0'dan büyük ve en fazla 1 olmalı.")


@dataclass(frozen=True)
class AppConfig:
    target_fps: int = 30
    monitor: int | None = None
    detection: DetectionConfig = field(default_factory=DetectionConfig)

    def __post_init__(self) -> None:
        if self.target_fps < 1:
            raise ValueError("Hedef FPS pozitif olmalı.")


DEFAULTS = AppConfig()


OcrDevice = Literal["cpu", "gpu", "auto", "rapid"]


@dataclass(frozen=True)
class OcrConfig:
    preprocessing: Literal["original", "gray", "otsu"] = "original"
    scale: float = 1.0
    padding: int = 48
    device: OcrDevice = "cpu"
    visual: bool = False
    yolo: bool = False

    def __post_init__(self) -> None:
        # Legacy callers may still pass visual=True. RF-DETR is archived.
        object.__setattr__(self, "visual", False)
        if self.preprocessing not in ("original", "gray", "otsu"):
            raise ValueError("OCR ön işleme yöntemi geçersiz.")
        if not 0.5 <= self.scale <= 4:
            raise ValueError("OCR ölçeği 0,5 ile 4 arasında olmalı.")
        if self.padding < 0:
            raise ValueError("OCR bağlam payı negatif olamaz.")
        if self.device not in ("cpu", "gpu", "auto", "rapid"):
            raise ValueError("OCR aygıtı seçimi geçersiz.")


OCR_DEFAULTS = OcrConfig()


@dataclass(frozen=True)
class SensitiveConfig:
    padding: int = 12

    def __post_init__(self) -> None:
        if self.padding < 0:
            raise ValueError("Hassas bölge güvenlik payı negatif olamaz.")


SENSITIVE_DEFAULTS = SensitiveConfig()
