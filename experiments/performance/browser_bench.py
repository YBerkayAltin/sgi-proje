"""Measure 1080p synthetic input through SGI and a headless Chromium canvas."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from time import perf_counter, sleep
from unittest.mock import patch
from urllib.parse import urlsplit

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import capture_session
from config import OcrConfig
from masking import MaskPolicy
from regional import RegionalConfig, region_view, translate
from robustness import Scene, motion


SIZE = (1920, 1080)
SOURCE_FPS = 30
MONITOR = dict(left=0, top=0, width=SIZE[0], height=SIZE[1], unique_id="synthetic")
BROWSER_PAGE = b"""<!doctype html>
<canvas width="1920" height="1080"></canvas>
<script>
const canvas = document.querySelector('canvas');
const display = canvas.getContext('2d');
let last = 0;
async function drawLatest() {
    try {
        const response = await fetch(`/frame/${last}`, {cache: 'no-store'});
        if (response.status === 200) {
            const bitmap = await createImageBitmap(await response.blob());
            if (bitmap.width !== canvas.width || bitmap.height !== canvas.height) {
                throw new Error('Incorrect frame dimensions');
            }
            display.drawImage(bitmap, 0, 0);
            bitmap.close();
            last = Number(response.headers.get('X-Frame-Id'));
            await fetch(`/drawn/${last}`, {method: 'POST'});
        }
    } catch (error) {
        await fetch('/error', {method: 'POST', body: error.message});
    }
    requestAnimationFrame(drawLatest);
}
requestAnimationFrame(drawLatest);
</script>
"""


class SyntheticCapture:
    def __init__(self):
        source = next(scene for scene in motion("dev") if scene.name == "dev-scroll-y")
        self.frames = []
        self.gold = []
        self.started = None
        for index, y in enumerate(range(96, 240, 12)):
            offset = (55, y)
            scene = Scene("scroll", SIZE)
            scene.image.paste(source.image, offset)
            pixels = scene.pixels()
            pixels[2:12, 2:12] = (index + 20, 63, 110)
            self.frames.append(pixels)
            self.gold.append([replace(gold, boxes=tuple(translate(box, offset) for box in gold.boxes))
                              for gold in source.gold])
        self.order = (*range(len(self.frames)), *range(len(self.frames) - 2, 0, -1))

    def frame(self, *_):
        elapsed = perf_counter() - self.started if self.started is not None else 0
        position = int(elapsed * SOURCE_FPS) % len(self.order)
        return self.frames[self.order[position]]

    def scores(self, image, index):
        if index not in range(len(self.gold)):
            raise RuntimeError("Synthetic frame marker is missing")
        return sum(any(np.any(region_view(image, box)) for box in item.boxes) for item in self.gold[index])


class CaptureHandle:
    def close(self):
        pass


class BrowserFrames:
    def __init__(self):
        self.lock = Lock()
        self.latest = (0, b"")
        self.drawn = {}
        self.error = None

    def handler(self):
        frames = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def respond(self, status, content_type=None, body=b"", frame_id=None):
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                if content_type is not None:
                    self.send_header("Content-Type", content_type)
                if frame_id is not None:
                    self.send_header("X-Frame-Id", str(frame_id))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = urlsplit(self.path).path
                if path == "/":
                    self.respond(200, "text/html; charset=utf-8", BROWSER_PAGE)
                    return
                if not path.startswith("/frame/") or not path[7:].isdigit():
                    self.respond(404)
                    return
                with frames.lock:
                    frame_id, body = frames.latest
                if frame_id <= int(path[7:]):
                    self.respond(204)
                else:
                    self.respond(200, "image/jpeg", body, frame_id)

            def do_POST(self):
                if self.path.startswith("/drawn/") and self.path[7:].isdigit():
                    with frames.lock:
                        frames.drawn.setdefault(int(self.path[7:]), perf_counter())
                elif self.path == "/error":
                    frames.error = self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 300)).decode()
                self.respond(204)

        return Handler

    def send(self, output):
        ok, jpeg = cv2.imencode(".jpg", output.image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("Failed to encode an approved browser frame")
        with self.lock:
            self.latest = (output.frame_id, jpeg.tobytes())


def percentiles(values):
    if not values:
        return None
    return {key: round(float(np.quantile(values, point)), 2) for key, point in (("p50", .5), ("p95", .95))}


def measure(session, source, frames, browser, duration, scene_ids):
    warm_deadline = perf_counter() + 100
    while (snapshot := session.snapshot()).output is None or snapshot.output.frame_id is None:
        if snapshot.ocr_fallback or not session.is_alive() or perf_counter() >= warm_deadline:
            raise RuntimeError(f"GPU pipeline failed to approve the initial frame ({snapshot.last_error})")
        sleep(.01)
    if snapshot.ocr_fallback:
        raise RuntimeError("GPU worker fell back to CPU")
    initial_uncovered = source.scores(snapshot.output.image, scene_ids[snapshot.output.frame_id])
    last_id = snapshot.output.frame_id
    frames.send(snapshot.output)
    while last_id not in frames.drawn:
        if frames.error or browser.poll() is not None or perf_counter() >= warm_deadline:
            raise RuntimeError(frames.error or "Chromium did not draw the initial frame")
        sleep(.01)

    start = source.started = perf_counter()
    start_capture_count = session.snapshot().capture_count
    rows = {}
    maximum_age = 0.0
    while perf_counter() - start < duration:
        snapshot = session.snapshot()
        output = snapshot.output
        if snapshot.ocr_fallback or not session.is_alive() or frames.error:
            raise RuntimeError(frames.error or "GPU pipeline stopped during collection")
        if output is not None and output.captured_at is not None:
            maximum_age = max(maximum_age, (perf_counter() - output.captured_at) * 1000)
        if (output is not None and output.frame_id is not None and output.frame_id != last_id
                and output.published_at is not None and output.captured_at >= start):
            rows[output.frame_id] = (output.captured_at, output.metrics.total_ms, output.metrics.ocr_ms,
                                     output.metrics.production_ms,
                                     source.scores(output.image, scene_ids[output.frame_id]))
            frames.send(output)
            last_id = output.frame_id
        sleep(.005)
    end = perf_counter()
    with frames.lock:
        drawn = {ident: at for ident, at in frames.drawn.items() if ident in rows and at <= end}
    if not drawn:
        raise RuntimeError("Chromium drew no measured frames")
    elapsed = end - start
    return {
        "elapsed_s": round(elapsed, 3), "source_target_fps": SOURCE_FPS,
        "capture_fps": round((snapshot.capture_count - start_capture_count) / elapsed, 2),
        "approval_fps": round(len(rows) / elapsed, 2), "browser_fps": round(len(drawn) / elapsed, 2),
        "approved_frames": len(rows), "browser_frames": len(drawn),
        "initial_uncovered_gold": initial_uncovered,
        "approved_frames_with_uncovered_gold": sum(missing > 0 for _, _, _, _, missing in rows.values()),
        "maximum_displayed_frame_age_ms": round(maximum_age, 2),
        "approval_ms": percentiles([approval for _, approval, _, _, _ in rows.values()]),
        "ocr_ms": percentiles([ocr for _, _, ocr, _, _ in rows.values()]),
        "production_ms": percentiles([production for _, _, _, production, _ in rows.values()]),
        "browser_ms": percentiles([(at - rows[ident][0]) * 1000 for ident, at in drawn.items()]),
    }


def run(args):
    source = SyntheticCapture()
    frames = BrowserFrames()
    held = Counter()
    scene_ids = {}
    complete = capture_session.SafeFrameManager.complete

    def record_result(manager, scan):
        approved = complete(manager, scan)
        if approved:
            scene_ids[scan.frame_id] = int(scan.image[3, 3, 0]) - 20
        elif source.started is not None:
            output = manager.output()
            held[output.failure or str(output.state)] += 1
        return approved

    with (ThreadingHTTPServer(("127.0.0.1", 0), frames.handler()) as server,
          TemporaryDirectory(prefix="sgi-browser-bench-", ignore_cleanup_errors=True) as profile,
          patch.object(capture_session.SafeFrameManager, "complete", record_result),
          patch.object(capture_session, "resolve_source", return_value=(MONITOR, MONITOR)),
          patch.object(capture_session, "MSS", CaptureHandle),
          patch.object(capture_session, "capture_bgr", source.frame)):
        http_thread = Thread(target=server.serve_forever, daemon=True)
        http_thread.start()
        browser = subprocess.Popen([
            args.browser, "--headless=new", "--no-first-run", "--disable-background-networking",
            "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
            "--window-size=1920,1080", f"--user-data-dir={profile}", f"http://127.0.0.1:{server.server_port}/",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        session = capture_session.CaptureSession(
            SOURCE_FPS, OcrConfig(device=args.device, visual=args.visual), MaskPolicy(),
            RegionalConfig(motion=args.motion, full_interval=args.full_interval),
        )
        try:
            session.set_smart_fields(args.smart_fields)
            session.configure(capture_session.SourceChoice(1, MONITOR["unique_id"]))
            result = measure(session, source, frames, browser, args.seconds, scene_ids)
        finally:
            source.started = None
            session.shutdown()
            session.join()
            browser.terminate()
            browser.wait(timeout=10)
            server.shutdown()
            http_thread.join()
    return {"size": SIZE, "scope": "synthetic input and headless Chromium canvas", "device": args.device,
            "motion": args.motion, "visual": args.visual, "smart_fields": args.smart_fields,
            "full_interval": args.full_interval,
            "withheld_ocr_results": dict(held), **result}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--browser", required=True)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--device", choices=("gpu", "rapid"), default="gpu")
    parser.add_argument("--motion", action="store_true")
    parser.add_argument("--visual", action="store_true")
    parser.add_argument("--smart-fields", action="store_true")
    parser.add_argument("--full-interval", type=float, default=30)
    print(json.dumps(run(parser.parse_args()), indent=2))
