from importlib.util import find_spec
import logging
import sys

# Windows spawn also executes this file in the OCR worker. Install before
# imports so Paddle's where.exe probes don't flash consoles over the GUI.
if sys.platform == "win32" and sys.executable.lower().endswith("pythonw.exe"):
    import subprocess

    class _WindowlessProcess(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            flags = kwargs.get("creationflags", 0)
            if len(args) <= 13 and not flags & (subprocess.CREATE_NEW_CONSOLE | subprocess.DETACHED_PROCESS):
                kwargs["creationflags"] = flags | subprocess.CREATE_NO_WINDOW
            super().__init__(*args, **kwargs)

    subprocess.Popen = _WindowlessProcess

_log = logging.getLogger(__name__)


def launch() -> int:
    from PySide6.QtWidgets import QApplication, QMessageBox

    try:
        from gui import run_gui
        from main import app_config, parse_args
        from ocr import paddle_model_dirs

        if any(find_spec(module) is None for module in ("paddle", "paddleocr")):
            raise ImportError("PaddleOCR")
        paddle_model_dirs()
        args = parse_args(gui_default=True)
        return run_gui(app_config(args), args)
    except ImportError:
        message = "Uygulama bağımlılıkları eksik. README dosyasındaki Windows kurulum adımlarını uygulayın."
    except FileNotFoundError:
        message = "Yerel PaddleOCR modelleri eksik. README dosyasındaki model hazırlama adımlarını uygulayın."
    except Exception:
        _log.exception("SensitiveScreenGuard başlatılamadı.")
        message = "Uygulama başlatılamadı. Windows masaüstü ve ekranın kullanılabilir olduğunu kontrol edin."
    app = QApplication.instance() or QApplication([])
    QMessageBox.critical(None, "SensitiveScreenGuard", message)
    return 1


if __name__ == "__main__":
    raise SystemExit(launch())
