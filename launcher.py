from importlib.util import find_spec


def launch() -> int:
    from PySide6.QtWidgets import QApplication, QMessageBox

    try:
        from config import AppConfig
        from gui import run_gui
        from main import parse_args
        from ocr import paddle_model_dirs

        if any(find_spec(module) is None for module in ("paddle", "paddleocr")):
            raise ImportError("PaddleOCR")
        paddle_model_dirs()
        args = parse_args()
        return run_gui(AppConfig(), args)
    except ImportError:
        message = "Uygulama bağımlılıkları eksik. README dosyasındaki Windows kurulum adımlarını uygulayın."
    except FileNotFoundError:
        message = "Yerel PaddleOCR modelleri eksik. README dosyasındaki model hazırlama adımlarını uygulayın."
    except Exception:
        message = "Uygulama başlatılamadı. Windows masaüstü ve ekranın kullanılabilir olduğunu kontrol edin."
    app = QApplication.instance() or QApplication([])
    QMessageBox.critical(None, "SensitiveScreenGuard", message)
    return 1


if __name__ == "__main__":
    raise SystemExit(launch())
