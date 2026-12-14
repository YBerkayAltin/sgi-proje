"""Compare compositor and browser behavior for display affinity on synthetic pixels."""
import ctypes
from contextlib import ExitStack
from ctypes import wintypes
import json
from pathlib import Path
import sys

import numpy as np
from mss import MSS
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from capture import DxcamCapture, capture_bgr
from ocr import OcrResult
from ocr_worker import Scan
from robustness import Scene
from safe_frame import CaptureSource, SafeFrameManager
from share_window import ShareWindow
from stage8_desktop import Browser, Fixture, client_origin, wait_for
from stage9_profile import event_wait
from time import perf_counter


def main(browser_exe):
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    with MSS() as desktop, ExitStack() as owned:
        monitor = desktop.primary_monitor
        scale = app.primaryScreen().devicePixelRatio()
        fixture = Fixture()
        fixture.move(35, 80)
        fixture.resize(520, 350)
        pattern = Scene("affinity", (round(520*scale), round(350*scale)))
        pattern.image.paste((240, 240, 240), (0, 0, *pattern.size))
        fixture.scene(pattern, pattern.size)
        fixture.show()
        owned.callback(fixture.close)
        share = ShareWindow()
        share.setWindowTitle(f"SSG stage15 affinity {int(perf_counter())}")
        share.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        share.move(60, 110)
        share.resize(300, 215)
        size = 320, 200
        source = CaptureSource("synthetic", (0, 0, *size), (0, 0, *size))
        manager = SafeFrameManager(source)
        picture = np.full((size[1], size[0], 3), (20, 24, 222), np.uint8)
        assert manager.queue(1, perf_counter()) and manager.begin(1)
        assert manager.complete(Scan(1, picture, False, OcrResult(input_sizes=(size,)), None))
        share.present(manager.output())
        share.show()
        share.raise_()
        owned.callback(share.close)
        event_wait(220)
        x, y = client_origin(share)
        roi = {"left": x + round(120*scale), "top": y + round(96*scale), "width": 32, "height": 32}
        user = ctypes.windll.user32
        affinity = user.SetWindowDisplayAffinity
        affinity.argtypes = wintypes.HWND, wintypes.DWORD
        affinity.restype = wintypes.BOOL
        handle = wintypes.HWND(int(share.winId()))
        owned.callback(affinity, handle, 0)

        def classify(frame):
            pixels = frame.astype(np.int16)
            if float(np.mean((pixels[..., 2] - pixels[..., 1]) > 100)) > .95:
                return "share_red"
            if float(np.mean(np.min(pixels, axis=2) > 210)) > .95:
                return "fixture_white"
            if float(np.mean(np.max(pixels, axis=2) < 16)) > .95:
                return "black"
            return "other"

        browser = None
        for value in (0, 0x11):
            applied = bool(affinity(handle, value))
            event_wait(330)
            with ExitStack() as capture:
                dxcam = DxcamCapture(monitor, roi)
                capture.callback(dxcam.close)
                dx, = wait_for(lambda: dxcam_frame(dxcam), "affinity DXcam")
                result = {"affinity": value, "set": applied, "DXcam": classify(dx),
                          "MSS": classify(capture_bgr(desktop, roi))}
            if browser is None:
                browser = Browser(owned, browser_exe, share.windowTitle(), (760, 340))
                result["browser_started"] = bool(browser.call("startCapture()"))
                event_wait(700)
            if value:
                # Change the approved synthetic image. A stale red window stream
                # must not be confused with a working browser output.
                color = np.full_like(picture, (24, 225, 22))
                assert manager.queue(2, perf_counter()) and manager.begin(2)
                assert manager.complete(Scan(2, color, False, OcrResult(input_sizes=(size,)), None))
                share.present(manager.output())
                event_wait(750)
            row = browser.call("""(() => {
              const v=document.querySelector('video');
              if (!v.videoWidth) return null;
              const c=document.createElement('canvas'); c.width=c.height=1;
              const ctx=c.getContext('2d');
              ctx.drawImage(v, v.videoWidth/2, v.videoHeight/2, 1, 1, 0, 0, 1, 1);
              const [r,g,b]=ctx.getImageData(0,0,1,1).data;
              return r-g>100 ? 'share_red' : g-r>100 ? 'share_green' :
                Math.max(r,g,b)<16 ? 'black' : 'other';
            })()""")
            result["browser"] = row
            print(json.dumps(result), flush=True)


def dxcam_frame(camera):
    frame = camera.grab()
    return None if frame is None else [frame]


if __name__ == "__main__":
    main(Path(sys.argv[1]))
