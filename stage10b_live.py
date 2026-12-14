"""Measure a native Qt sharing window in Chromium using synthetic source pixels."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
import hmac
import json
import math
import os
from pathlib import Path
from secrets import token_bytes
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch

import cv2
from mss import MSS
import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication

import capture_session
import safe_frame
from capture import DxcamCapture, select_monitor
from capture_session import CaptureSession, SourceChoice
from config import OcrConfig
from gui import ControlWindow
from masking import MaskPolicy
from ocr_worker import OcrWorker
from regional import RegionalConfig
from regional import region_view
from robustness import Scene, motion
from safe_frame import FrameState, SafeFrameManager
from share_window import ShareWindow
from stage8_benchmark import new_scenes
from stage8_desktop import Browser, Fixture, client_origin, masks
from stage9_profile import Probe, event_wait, stats


SIZE = (1280, 720)
TILE = (24, 24, 22)
VIDEO = r"""(() => {
 const video = document.querySelector('video');
 const canvas = document.createElement('canvas');
 const ctx = canvas.getContext('2d', {willReadFrequently: true});
 window.ssgFrames = [];
 window.ssgSource = [1280, 720];
 const record = (now, presented, method, onlyChanged=false, fullSize=false) => {
   const [w,h] = window.ssgSource;
   const vw = video.videoWidth, vh = video.videoHeight;
   let bits = 0;
   let maskFractions;
   if (vw && vh) {
     const cw = fullSize ? vw : Math.ceil(vw/2), ch = fullSize ? vh : Math.ceil(vh/2);
     if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
     ctx.imageSmoothingEnabled = false;
     ctx.drawImage(video,0,0,cw,ch);
     const pixels = ctx.getImageData(0,0,cw,ch).data;
     const a=[0,0,0], b=[0,0,0];
     for(let i=0; i<pixels.length; i+=4) {
       const [r,g,c] = [pixels[i],pixels[i+1],pixels[i+2]];
       const px=(i/4)%cw, py=Math.floor(i/4/cw);
       const p = px<cw/4&&py<ch/3&&r>120&&r>g+45&&r>c+45 ? a
         : px>3*cw/4&&py>2*ch/3&&g>120&&g>r+45&&g>c+45 ? b : null;
       if (p) { p[0]+=px; p[1]+=py; p[2]++; }
     }
     if(a[2]>2 && b[2]>2) {
       const sx=(b[0]/b[2]-a[0]/a[2])/(w-20), sy=(b[1]/b[2]-a[1]/a[2])/(h-20);
       const x=a[0]/a[2]-9.5*sx, y=a[1]/a[2]-9.5*sy;
       const at=(j) => {
         const py = Math.round(y+35*sy), px = Math.round(x+(35+22*j)*sx);
         if (!fullSize) return pixels[4*(py*cw+px)];
         let sum = 0;
         for (let dy=-1;dy<=1;dy++) for (let dx=-1;dx<=1;dx++) sum += pixels[4*((py+dy)*cw+px+dx)];
         return sum/9;
       };
       const light = at(0), dark = at(1);
       if (light>180 && dark<90)
         for(let j=0;j<12;j++) if(at(j+2)>(fullSize ? (light+dark)/2 : 150)) bits+=2**j;
       const boxes = window.ssgDiagnosticBoxes?.[bits];
       if (boxes) maskFractions = boxes.map(([left, top, width, height]) => {
         let black = 0, count = 0;
         for (let j = Math.ceil(y+top*sy); j < Math.min(ch, y+(top+height)*sy); j++) {
           for (let k = Math.ceil(x+left*sx); k < Math.min(cw, x+(left+width)*sx); k++) {
             if (j < 0 || k < 0) continue;
             const p = 4*(j*cw+k);
             count++;
             black += pixels[p]<24 && pixels[p+1]<24 && pixels[p+2]<24;
           }
         }
         return count ? black/count : 0;
       });
     }
   }
   if (!onlyChanged || bits !== lastToken) window.ssgFrames.push({token:bits,browser_ms:now,presented,method,
     mask_fractions:maskFractions});
   lastToken = bits;
   return bits;
 };
 let callbacks = false, lastCallback = 0, lastDecoded = 0, lastToken = -1;
 const next = (now, metadata) => {
   video.requestVideoFrameCallback(next);
   lastCallback = now;
   lastDecoded = video.getVideoPlaybackQuality().totalVideoFrames;
   record(now, metadata.presentedFrames, 'rvfc');
 };
 video.addEventListener('playing', () => {
   if (!callbacks) { callbacks = true; video.requestVideoFrameCallback(next); }
 });
 setInterval(() => {
   if (video.paused || video.readyState < 2) return;
   const now = performance.now(), decoded = video.getVideoPlaybackQuality().totalVideoFrames;
   if (decoded > lastDecoded && now-lastCallback > (window.ssgFast ? 45 : 500)) {
     lastDecoded = decoded;
     record(now, decoded, 'video_quality_poll');
   }
 }, 20);
 window.ssgDrain = () => {
   const now = performance.now();
   if (!video.paused && video.readyState >= 2 && now-lastCallback > 500) {
     record(now, video.getVideoPlaybackQuality().totalVideoFrames, 'cdp_probe', true);
   }
   return window.ssgFrames.splice(0);
 };
 window.ssgFullToken = () => record(performance.now(), video.getVideoPlaybackQuality().totalVideoFrames,
                                   'full_canvas_probe', true, true);
 return true;
})()"""


def emit(kind, **fields):
    sys.stdout.write(json.dumps({"kind": kind, **fields}, ensure_ascii=True, allow_nan=False) + "\n")
    sys.stdout.flush()


def decode(frame):
    x, y, block = TILE
    colors = frame[y+11, x+11:x+14*block:block, 2]
    if len(colors) != 14 or colors[0] < 180 or colors[1] > 90:
        return 0
    return sum(1 << i for i, bright in enumerate(colors[2:] > 150) if bright)


def source_scene(original, token, *, offset=(25, 94), width=SIZE[0]):
    scene = Scene(original.name, SIZE)
    x, y = offset
    scene.image.paste(original.image, offset)
    scene.gold = [replace(value, boxes=tuple((a+x, b+y, w, h) for a,b,w,h in value.boxes))
                  for value in original.gold]
    start, top, block = TILE
    for i, bit in enumerate([True, False, *(bool(token & (1 << i)) for i in range(12))]):
        scene.draw.rectangle((start+i*block, top, start+(i+1)*block-1, top+block-1),
                             fill=(250, 250, 250) if bit else (18, 18, 18))
    return scene, (width, SIZE[1])


class StreamFixture(Fixture):
    stream_token = None

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.stream_token is None:
            return
        painter = QPainter(self)
        scale = self.devicePixelRatioF()
        x, y, tile = TILE
        for index in range(12):
            tone = 250 if self.stream_token & (1 << index) else 18
            painter.fillRect(QRectF((x+(index+2)*tile)/scale, y/scale, tile/scale, tile/scale),
                             QColor(tone, tone, tone))
        painter.end()

    def prepare(self, scene):
        pixels = np.asarray(scene.image).copy()
        pixels[2:18, 2:18] = (252, 21, 24)
        pixels[-18:-2, -18:-2] = (10, 235, 65)
        width, height = scene.size
        picture = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGB888).copy()
        picture.setDevicePixelRatio(self.devicePixelRatioF())
        return picture, pixels[:, :, ::-1].copy()


def gpu_samples(stop):
    command = ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"]
    while not stop.is_set():
        try:
            result = subprocess.check_output(command, text=True, timeout=4, creationflags=subprocess.CREATE_NO_WINDOW)
            for line in result.splitlines():
                name, util, used, total = (v.strip() for v in line.split(","))
                emit("gpu_resource", at=perf_counter(), name=name, gpu_pct=int(util), vram_mib=int(used), total_mib=int(total))
        except (OSError, ValueError, subprocess.SubprocessError) as failure:
            emit("gpu_resource_unavailable", error=type(failure).__name__)
            return
        stop.wait(1)


def run(args):
    global SIZE
    SIZE = (1920, 1080) if args.resolution == 1080 else (1280, 720)
    start = perf_counter()
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    with MSS() as desktop:
        monitor = select_monitor(desktop, None)
        number = desktop.monitors.index(monitor)
    dpr = app.primaryScreen().devicePixelRatio()
    fixture = StreamFixture()
    wide = args.resolution == 1080
    fixture.move(20, math.ceil(174/dpr) if wide else 65)
    fixture.resize(math.ceil(SIZE[0]/dpr), math.ceil(SIZE[1]/dpr))
    scenes = {item.name.removeprefix("dev-"): item for item in motion("dev")}
    trial_offsets = [(25, 94 + 12*i) for i in (*range(17), *range(15, -1, -1))]
    rich = next(iter(new_scenes("eval")))
    pending = {}
    approvals = {}
    approval_ids = {}
    published_frames = set()
    mask_failures = []
    token = 0
    fault = False
    workers = set()
    trace_key = token_bytes(32) if args.trace_ocr else None

    def show(name, original, *, offset=(25, 94), width=SIZE[0]):
        nonlocal token
        token += 1
        scene, bounds = source_scene(original, token, offset=offset, width=width)
        pending[token] = (scene, perf_counter(), bounds)
        emit("event", name=name, token=token, at=pending[token][1], size=bounds)
        fixture.scene(scene, bounds)
        return token

    def digest(data):
        return hmac.digest(trace_key, data, "sha256").hex()

    def block_record(block):
        label, separator, _ = block.text.strip().partition(":")
        return {"box": block.bounds, "polygon": block.polygon, "confidence": block.confidence,
                "explicit_iban_label": bool(separator and label.strip().casefold() == "iban"),
                "text_hmac": digest(block.text.encode("utf-8"))}

    def request_trace(request):
        source = request.source
        emit("request_trace", frame=request.frame_id, generation=request.generation, capture=request.backend,
             monitor_hmac=digest(str(source.monitor).encode("utf-8")), monitor_bounds=source.monitor_bounds,
             region=source.region, native_ticks=request.native_ticks, captured_at=request.captured_at,
             capture_done_at=request.capture_done_at)

    def detection_trace(_begin, end, result, ident, ocr, *_):
        emit("detection_trace", frame=ident, at=end, blocks=[block_record(block) for block in ocr.texts],
             findings=[{"category": hit.category, "status": hit.status, "box": hit.source_bounds,
                        "values": [span.block.bounds for span in hit.sources],
                        "labels": [span.block.bounds for span in hit.label_sources]}
                       for hit in result.findings])

    def publication_trace(_begin, end, published, _session, generation, manager, _status, *_args, **_kwargs):
        output = manager.output() if manager is not None else None
        if published and output is not None and output.frame_id is not None and output.frame_id not in published_frames:
            published_frames.add(output.frame_id)
            emit("publication_trace", frame=output.frame_id, token=decode(output.image), generation=generation, at=end)

    with ExitStack() as stack:
        probe = Probe(stack, verbose=False)
        stop = Event()
        telemetry = Thread(target=gpu_samples, args=(stop,), daemon=True)
        telemetry.start()
        stack.callback(telemetry.join, 5)
        stack.callback(stop.set)
        initial = show("initial_content", scenes["scroll-y"] if args.motion_trial or args.stream else scenes["initial"])
        fixture.show()
        stack.callback(fixture.close)
        event_wait(220)
        x, y = client_origin(fixture)
        widths = (SIZE[0], SIZE[0]-32)
        assert (x + SIZE[0] + (0 if wide else 400) <= monitor["left"] + monitor["width"] and
                y + SIZE[1] <= monitor["top"] + monitor["height"]), "Sentetik kaynak ve paylaşım penceresi sığmadı"
        raw_grab = capture_session.capture_bgr
        raw_dx_init = DxcamCapture.__init__
        raw_dx = DxcamCapture.grab
        rejected_source_tokens = set()
        stream_expected = {}
        measured = defaultdict(list)
        stream_guard = defaultdict(int)

        def record_time(name):
            def measure(begin, end, *_args, **_kwargs):
                measured[name].append((end-begin)*1000)
            return measure

        if args.profile:
            for owner, method, name in (
                (capture_session, "resolve_source", "source_ms"), (DxcamCapture, "grab", "capture_ms"),
                (SafeFrameManager, "plan", "plan_ms"), (SafeFrameManager, "_plan_motion", "motion_ms"),
                (safe_frame, "pixel_changes", "pixels_ms"), (safe_frame, "analyze_sensitive", "rules_ms"),
                (SafeFrameManager, "_retained_protections", "retention_ms"),
                (SafeFrameManager, "complete", "approval_ms"), (OcrWorker, "submit", "submit_copy_ms"),
                (ShareWindow, "present", "qt_present_ms"), (ShareWindow, "paintEvent", "qt_paint_ms"),
            ):
                Probe.tap(stack, owner, method, record_time(name))
            raw_dx = DxcamCapture.grab

        def guard(image):
            if image is None:
                return None
            current = fixture.expected
            h, w = image.shape[:2]
            if h != SIZE[1] or w not in widths:
                return None
            key = decode(image)
            if key in stream_expected:
                expected = stream_expected[key]
                samples = image[64::48, ::48, 1]
                ref = expected[64::48, ::48, 1]
                # Qt's fractional-DPI rasterization can shift pixels inside sentinel edges.
                red = image[2:18, 2:18].astype(np.int16)
                green = image[-18:-2, -18:-2].astype(np.int16)
                anchored = (np.any(red[:, :, 2] - red[:, :, 1] > 130) and
                            np.any(green[:, :, 1] - green[:, :, 2] > 130))
                score = float(np.corrcoef(samples.ravel(), ref.ravel())[0, 1]) if anchored and samples.std() > 5 else 0
                stream_guard["valid_anchors" if anchored else "wrong_anchors"] += 1
                if score > .92:
                    return image
                stream_guard["sample_mismatch"] += 1
                return None
            if stream_expected:
                stream_guard["unknown_marker"] += 1
            if args.capture == "mss":
                return image if np.array_equal(image, current[:h,:w]) else None
            sample = image[::8,::8,1].ravel()
            expected = decode(current)
            score = float(np.corrcoef(sample, current[:h,:w][::8,::8,1].ravel())[0,1]) if key == expected and sample.std() > 5 else None
            if score is not None and score > .92:
                return image
            if (args.motion_trial or args.resolution == 1080) and expected not in rejected_source_tokens:
                rejected_source_tokens.add(expected)
                emit("fixture_rejected", expected=expected, marker=key, correlation=score)
            return None

        stack.enter_context(patch.object(capture_session, "capture_bgr", lambda desktop, region:
                                  guard(raw_grab(desktop, region)) if (region["left"],region["top"]) == (x,y) else None))

        def trace_dxcam(step, operation, *params):
            try:
                return operation(*params)
            except Exception as error:
                emit("dxcam_error", step=step, error=type(error).__name__, detail=str(error))
                raise

        stack.enter_context(patch.object(DxcamCapture, "__init__", lambda *params: trace_dxcam("init", raw_dx_init, *params)))
        stack.enter_context(patch.object(DxcamCapture, "grab", lambda camera: trace_dxcam("grab", lambda: guard(raw_dx(camera)))))

        def accepted(begin, end, ok, manager, scan):
            if not ok:
                emit("approval_rejected", at=end, frame=scan.frame_id, error=scan.result.error,
                     reason=manager.output().failure)
                if trace_key is not None:
                    output = manager.output()
                    emit("rejection_trace", frame=scan.frame_id, held_frame=output.frame_id, reason=output.failure)
                return
            output = manager.output()
            key = decode(output.image)
            cover = (None if key not in pending else
                     masks(output.image, pending[key][0]) if not args.stream else {
                         "full": len(pending[key][0].gold), "partial": 0, "uncovered": 0})
            missing = (None if key not in pending else
                       [str(value.category) for value in pending[key][0].gold
                        if any(np.any(region_view(output.image, box)) for box in value.boxes)])
            if missing:
                mask_failures.append(key)
                if args.stream:
                    cover = masks(output.image, pending[key][0])
            approvals[key] = (output.published_at, cover)
            approval_ids[key] = (output.frame_id, output.metrics.mode)
            emit("approval", token=key, frame=output.frame_id, at=output.published_at,
                 capture_to_approval_ms=output.metrics.total_ms, mode=output.metrics.mode, masks=cover, missing=missing,
                 reason=output.metrics.reason, motion_ms=output.metrics.motion_ms, reused_pixels=output.metrics.reused_pixels,
                 visual_ms=output.metrics.visual_ms, field_ms=output.metrics.field_ms)

        def submitted(begin, end, ok, worker, ident, captured, image, *_args, **_kwargs):
            nonlocal fault
            if ok:
                workers.add(worker)
                emit("job", at=begin, frame=ident, token=decode(image), device=worker.device)
                if trace_key is not None:
                    emit("input_trace", frame=ident, token=decode(image), at=begin, captured_at=captured,
                         grabbed_bgr_hmac=digest(image.tobytes()), submitted_bgr_hmac=digest(worker.image.tobytes()))
                if fault and worker.context and worker.context.process:
                    fault = False
                    worker.context.process.terminate()

        def received(begin, end, scan, *_args, **_kwargs):
            if scan is not None:
                r = scan.result
                emit("ocr", at=end, frame=scan.frame_id, elapsed_ms=r.elapsed_ms, model_load_ms=r.model_load_ms,
                     worker_start=scan.started_at, worker_end=scan.finished_at,
                     first_predict_ms=r.first_prediction_ms, error=r.error, regions=r.input_sizes,
                     visual_ms=scan.visual.elapsed_ms if scan.visual else None,
                     visual_error=scan.visual.error if scan.visual else None)
                if trace_key is not None:
                    emit("ocr_trace", frame=scan.frame_id, token=decode(scan.image), at=end,
                         started_at=scan.started_at, finished_at=scan.finished_at, crops=r.regions,
                         returned_bgr_hmac=digest(scan.image.tobytes()),
                         blocks=[block_record(block) for block in r.texts])

        Probe.tap(stack, SafeFrameManager, "complete", accepted)
        if args.motion_trial:
            def planned(_begin, end, plan, *_args, **_kwargs):
                emit("plan", at=end, reason=plan.reason, shift=plan.shift, motion_ms=plan.motion_ms)

            Probe.tap(stack, SafeFrameManager, "plan", planned)
        Probe.tap(stack, OcrWorker, "submit", submitted)
        Probe.tap(stack, OcrWorker, "poll", received)
        choices = [(f"Sentetik {width}", SourceChoice(number, monitor.get("unique_id"),
                    (x-monitor["left"], y-monitor["top"], width, SIZE[1]))) for width in widths]
        if trace_key is not None:
            Probe.tap(stack, safe_frame, "analyze_sensitive", detection_trace)
        if trace_key is not None or args.stream:
            Probe.tap(stack, CaptureSession, "_publish", publication_trace)
        session = CaptureSession(30, OcrConfig(device=args.ocr), MaskPolicy(), RegionalConfig(),
                                 on_request=request_trace if trace_key is not None else None, prewarm=args.prewarm)
        stack.callback(session.join)
        stack.callback(session.shutdown)
        session.set_capture_backend(args.capture)
        control = ControlWindow(session, choices, 0)
        stack.callback(control.close)
        control.ocr_engine.setCurrentIndex(control.ocr_engine.findData(args.ocr))
        control.motion.setChecked(args.motion)
        control.visual.setChecked(args.visual)
        control.smart_fields.setChecked(args.smart_fields)
        control.open_share()
        share = control.share
        title = f"SSG 10B Synthetic {os.getpid()}"
        share.setWindowTitle(title)
        if wide:
            share.setMinimumSize(180, 85)
            share.resize(350, 92)
            share.move(32, 0)
        else:
            share.resize(490, 300)
            share.move(math.ceil((x+SIZE[0]+24)/dpr), 65)
        event_wait(80)
        assert not capture_session.share_overlaps(int(share.winId()), (x, y, *SIZE)), "Test paylaşım penceresi kaynakla kesişiyor"
        emit("environment", started_at=start, capture=args.capture, ocr=args.ocr, browser=args.browser.name,
             monitor=[monitor["width"],monitor["height"]], dpr=dpr, size=SIZE, motion=args.motion,
             visual=args.visual, smart_fields=args.smart_fields)
        browser = Browser(stack, args.browser, title, (580, 0) if wide else (x+SIZE[0]+48, 420))
        assert browser.call(VIDEO)
        browser.call(f"window.ssgSource = {json.dumps(SIZE)}; window.ssgFast = {json.dumps(bool(args.stream))}; true")
        assert browser.call("startCapture()")
        diagnostic_boxes = {}
        if args.motion_trial:
            for key, offset in enumerate(trial_offsets, 1):
                scene, _ = source_scene(scenes["scroll-y"], key, offset=offset)
                diagnostic_boxes[key] = [box for value in scene.gold for box in value.boxes]
        elif trace_key is not None:
            for key in (4, 11, 15, 23, 27):
                offset = (25, 94) if key == 4 else (25, 100+((key-10) % 12)*12)
                scene, _ = source_scene(scenes["scroll-y"], key, offset=offset)
                diagnostic_boxes[key] = [box for value in scene.gold if str(value.category) == "IBAN"
                                         for box in value.boxes]
        if diagnostic_boxes:
            browser.call(f"window.ssgDiagnosticBoxes = {json.dumps(diagnostic_boxes)}")

        sampled = 0.0
        video_frames = []
        def drain():
            nonlocal sampled
            now = perf_counter()
            if now-sampled < .12:
                return
            sampled = now
            video_frames.extend(browser.call("window.ssgDrain()") or [])
            view = session.snapshot()
            emit("capture_sample", at=now, captures=view.capture_count, distinct=view.distinct_count,
                 fps=view.capture_fps, distinct_fps=view.distinct_fps, status=view.status,
                 capture=view.capture_backend, ocr=view.ocr_device, ocr_fallback=view.ocr_fallback,
                 capture_fallback=view.capture_fallback, model=view.model_state, gpu=view.gpu_name)
            if not hasattr(drain,"resource") or now-drain.resource >= 1:
                drain.resource=now
                emit("cpu_ram", at=now, groups=probe.resources())

        def wait(check, name, seconds=105):
            deadline = perf_counter()+seconds
            while perf_counter() < deadline:
                drain()
                value = check()
                if value:
                    return value
                event_wait(20)
            raise RuntimeError(f"Zaman aşımı: {name}")

        def first_black():
            row = browser.call("inspectCapture([], [])")
            return row if row and row.get("surface") == "window" and row.get("center_black",0) > .98 else None

        def verify(key, *, approval_timeout=None):
            scene, mark, bounds = pending[key]
            wait(lambda: key in approvals, f"onay {key}", approval_timeout or (12 if args.short else 105))
            next_probe = perf_counter() + 0.6

            def seen():
                nonlocal next_probe
                if any(row["token"] == key for row in video_frames):
                    return True
                if perf_counter() >= next_probe:
                    next_probe = perf_counter() + 0.5
                    browser.call("window.ssgFullToken()")
                return False

            try:
                wait(seen, f"tarayıcı işaretçisi {key}", 12)
            except RuntimeError:
                emit("video_probe_failure", token=key, observed=sorted({r["token"] for r in video_frames}),
                     sample=browser.call(f"inspectCapture({json.dumps(bounds)}, [], null, true)"))
                raise
            published, cover = approvals[key]
            assert cover
            assert all(item["token"] in approvals for item in video_frames if item["token"]), "Onaysız işaretçi"
            boxes = [box for value in scene.gold for box in value.boxes]
            image = browser.call(f"inspectCapture({json.dumps(bounds)}, {json.dumps(boxes)}, null, true)")
            assert image["surface"] == "window"
            fractions = image["mask_fractions"]
            verified = (len(fractions) == len(boxes) and all(f > .97 for f in fractions)
                        and cover["uncovered"] == cover["partial"] == 0)
            if not verified and key not in mask_failures:
                mask_failures.append(key)
            frame = next(r for r in video_frames if r["token"] == key)
            emit("video_observed", token=key, event_to_approval_ms=(published-mark)*1000,
                 event_to_video_ms=(frame["browser_ms"] / 1000 + clock - mark)*1000,
                 mask_fractions=fractions, verified=verified, surface=image["surface"], dimensions=image["dimensions"])

        def hold(label, duration):
            now = perf_counter()
            emit("phase", name=label, edge="start", at=now)
            wait(lambda: perf_counter()-now >= duration, label, duration+4)
            emit("phase", name=label, edge="end", at=perf_counter())

        def stream(duration):
            nonlocal token
            offsets = [25 + i*12 for i in (*range(12), *range(11, 0, -1))]
            variants = []
            for y in offsets:
                scene, _ = source_scene(scenes["scroll-y"], 0, offset=(25, 94+y))
                variants.append((scene, *fixture.prepare(scene)))
            budget = math.ceil(duration * 30) + 30
            boxes = {}
            for i in range(budget):
                scene, _, _ = variants[i % len(variants)]
                boxes[token+1+i] = [box for value in scene.gold for box in value.boxes]
            browser.call(f"window.ssgDiagnosticBoxes = {json.dumps(boxes)}")
            timer = QTimer()
            timer.setTimerType(Qt.TimerType.PreciseTimer)
            last = token

            def tick():
                nonlocal token
                if token >= last + budget:
                    return
                scene, fixture.picture, expected = variants[(token-last) % len(variants)]
                token += 1
                stream_expected[token] = expected
                pending[token] = (scene, perf_counter(), SIZE)
                fixture.stream_token = token
                fixture.repaint()
                emit("event", name="stream30", token=token, at=pending[token][1], size=SIZE)

            timer.timeout.connect(tick)
            started = perf_counter()
            emit("phase", name="stream30", edge="start", at=started)
            timer.start(33)
            try:
                wait(lambda: perf_counter() - started >= duration, "30 FPS hareket", duration+5)
            finally:
                timer.stop()
                emit("phase", name="stream30", edge="end", at=perf_counter())
            hold("stream_drain", 0.7)
            for row in video_frames:
                key, fractions = row["token"], row.get("mask_fractions")
                if key in boxes and (key not in approvals or not fractions or any(f < .97 for f in fractions)):
                    mask_failures.append(key)
            return any(row["token"] in boxes for row in video_frames)

        def release_controls():
            control.pause_capture()
            paused = session.snapshot()
            assert paused.status == "paused" and paused.output.frame_id is not None
            event_wait(160)
            assert session.snapshot().output.image is paused.output.image
            box = (SIZE[0] - 170, 120, 88, 56)
            control._commit_masks((box,))
            assert session.snapshot().output is None
            wait(first_black, "manuel maske sonrası siyah", 12)
            control.start_capture()
            key = show("release_manual", scenes["initial"])
            verify(key)
            checked = browser.call(f"inspectCapture({json.dumps(SIZE)}, {json.dumps([box])}, null, true)")
            assert min(checked["mask_fractions"]) > .97
            emit("release_check", name="manual", masked=checked["mask_fractions"])
            if args.screenshot:
                assert share.grab().save(str(args.screenshot))

            control.panic()
            assert session.snapshot().status == "panic" and session.snapshot().output is None
            wait(first_black, "acil karartma", 12)
            hold("panic", .5)
            assert session.snapshot().output is None
            control.start_capture()
            verify(show("release_resume", scenes["type"]))
            emit("release_check", name="panic_and_resume")

            control.source.setCurrentIndex(1)
            assert session.snapshot().output is None
            browser.call(f"window.ssgSource = [{widths[1]}, {SIZE[1]}]")
            verify(show("release_source_change", scenes["initial"], width=widths[1]))
            emit("release_check", name="source_change")
            return widths[1]

        try:
            try:
                wait(first_black, "başlangıçta siyah", 18)
            except RuntimeError:
                emit("initial_black_probe_failure", sample=browser.call("inspectCapture([], [])"))
                raise
            offsets = []
            for _ in range(5):
                a = perf_counter()
                value = browser.call("performance.now()") / 1000
                b = perf_counter()
                offsets.append((b-a, (a+b)/2-value))
            rtt, clock = min(offsets)
            emit("clock", minimum_rtt_ms=rtt*1000, offset=clock)
            if args.prewarm:
                wait(lambda: session.snapshot().model_state in ("ready", "unavailable"), "arka plan modeli", 120)
                assert session.snapshot().output is None and session.snapshot().capture_count == 0
                emit("prewarm", at=perf_counter(), idle_capture_count=session.snapshot().capture_count)
            action = perf_counter()
            pending[initial] = (pending[initial][0], action, SIZE)
            emit("phase", name="cold", edge="start", at=action)
            control.start_capture()
            verify(initial, approval_timeout=220 if args.ocr == "rapid" or args.visual else 105)
            view = session.snapshot()
            assert (view.capture_backend, view.ocr_device) == (args.capture, args.ocr)
            worker, = workers
            warm = worker.warm_result
            emit("startup", first_approval_ms=(approvals[initial][0]-action)*1000,
                 gpu_warm_ms=worker.warm_elapsed_ms, gpu_model_load_ms=warm.model_load_ms if warm else None,
                 action_at=action, gpu=view.gpu_name)
            emit("phase", name="cold", edge="end", at=perf_counter())
            trial_timeout = False
            if args.stream:
                trial_timeout = not stream(args.stream)
            elif args.motion_trial:
                hold("static", 1)
                emit("phase", name="scroll_burst", edge="start", at=perf_counter())
                for offset in trial_offsets[1:]:
                    key = show("scroll_burst", scenes["scroll-y"], offset=offset)
                    before = perf_counter()
                    wait(lambda: perf_counter()-before >= .125, "scroll cadence", 4)
                emit("phase", name="scroll_input", edge="end", at=perf_counter())
                try:
                    verify(key, approval_timeout=8)
                except RuntimeError as error:
                    trial_timeout = True
                    emit("trial_timeout", token=key, reason=str(error))
                emit("phase", name="scroll_burst", edge="end", at=perf_counter())
            elif args.iban_only:
                for target in (11, 15, 23, 27):
                    control.stop_capture()
                    assert session.snapshot().output is None
                    token = target - 1
                    key = show("iban_target", scenes["scroll-y"], offset=(25, 100+((target-10) % 12)*12))
                    control.start_capture()
                    verify(key, approval_timeout=12)
            elif not args.soak:
                hold("static", args.hold)
                for name, row in [("typing",scenes["type"]),("deletion",scenes["clear"]),("scroll",scenes["scroll-y"]),
                                  ("moving_window_content",scenes["move"]),("tab",scenes["tab"]),
                                  ("many_sensitive",rich),("new_password",scenes["open"]),("iban_three_lines",scenes["resize"])]:
                    verify(show(name, row))
                emit("phase", name="scroll_burst", edge="start", at=perf_counter())
                for i in range(24):
                    key = show("scroll_burst", scenes["scroll-y"], offset=(25, 100+(i%12)*12))
                    before = perf_counter()
                    wait(lambda: perf_counter()-before >= .125, "scroll cadence", 4)
                verify(key)
                emit("phase", name="scroll_burst", edge="end", at=perf_counter())
            width = release_controls() if args.release_controls else SIZE[0]
            if args.soak:
                deadline = perf_counter() + args.soak
                emit("phase", name="release_soak", edge="start", at=perf_counter())
                while perf_counter() < deadline:
                    verify(show("release_soak", scenes["type" if token % 2 else "initial"], width=width),
                           approval_timeout=12)
                    hold("release_soak_hold", min(5, max(0, deadline - perf_counter())))
                emit("phase", name="release_soak", edge="end", at=perf_counter())
            if args.short or args.iban_only or args.motion_trial or args.stream:
                assert session.snapshot().ocr_device == args.ocr and not session.snapshot().ocr_fallback
            else:
                share.resize(465, 326)
                verify(show("resize_share", scenes["type"]))
                control.source.setCurrentIndex(1)
                assert session.snapshot().output is None or session.snapshot().output.frame_id is None
                browser.call(f"window.ssgSource = [{widths[1]}, {SIZE[1]}]")
                verify(show("source_change", scenes["initial"], width=widths[1]))
                if args.endurance_before_fault:
                    hold("endurance_selected_device", args.endurance)
                before = session.snapshot().output
                fault = True
                key = show("worker_crash", scenes["suffix"], width=widths[1])
                failed = wait(lambda: (out := session.snapshot().output) and out.state == FrameState.FAILED and out,
                              "worker crash", 40)
                assert failed.frame_id == before.frame_id and failed.image is before.image
                verify(key)
                assert session.snapshot().ocr_device == "cpu"
                emit("crash_recovery", held_frame=before.frame_id, device=session.snapshot().ocr_device)
                hold("endurance", 2 if args.endurance_before_fault else args.endurance)
            incomplete = []
            if args.stream:
                if trial_timeout:
                    incomplete.append(token)
            elif args.motion_trial:
                if trial_timeout:
                    incomplete.append(key)
                for row in video_frames:
                    token_seen = row["token"]
                    fractions = row.get("mask_fractions")
                    if token_seen in diagnostic_boxes and fractions is not None and (
                            len(fractions) != len(diagnostic_boxes[token_seen]) or any(f < .97 for f in fractions)):
                        mask_failures.append(token_seen)
            elif args.require_masked and trace_key is not None:
                required = (11, 15, 23, 27) if args.capture == "dxcam" and args.ocr in ("gpu", "rapid") else (4,)
                for key in required:
                    sampled = [row["mask_fractions"] for row in video_frames if row["token"] == key
                               and "mask_fractions" in row]
                    frame, mode = approval_ids.get(key, (None, None))
                    if not sampled or frame not in published_frames or (key != 4 and mode != "full"):
                        incomplete.append(key)
                    if any(len(fractions) != len(diagnostic_boxes[key]) or any(f < .97 for f in fractions)
                           for fractions in sampled):
                        mask_failures.append(key)
            status = "mask_misses" if mask_failures else "incomplete" if incomplete else "passed"
            emit("finish", status=status, mask_failures=sorted(set(mask_failures)), unexercised=incomplete)
        finally:
            for row in video_frames:
                emit("video_frame", **row)
            if args.profile:
                emit("profile_times", **{name: stats(values) for name, values in measured.items()})
            if args.stream:
                emit("stream_guard", **stream_guard)
    if args.short or args.iban_only or args.motion_trial or args.stream:
        emit("closed", session_stopped=not session.is_alive())
    return int(args.require_masked and bool(mask_failures or incomplete))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", choices=("mss", "dxcam"), required=True)
    parser.add_argument("--ocr", choices=("cpu", "gpu", "rapid"), required=True)
    parser.add_argument("--browser", type=Path, required=True)
    parser.add_argument("--hold", type=float, default=4)
    parser.add_argument("--endurance", type=float, default=12)
    parser.add_argument("--endurance-before-fault", action="store_true")
    parser.add_argument("--short", action="store_true", help="Bitiş stresi ve hata enjeksiyonu olmadan kısa paylaşım testi.")
    parser.add_argument("--iban-only", action="store_true", help="Dört IBAN sahnesini ayrı başlangıç onaylarında doğrula.")
    parser.add_argument("--motion", action="store_true", help="Uygulamada kaydırma takibini etkinleştir.")
    parser.add_argument("--visual", action="store_true", help="Screenpipe görsel tespitini etkinleştir.")
    parser.add_argument("--smart-fields", action="store_true", help="Akıllı giriş alanı tespitini etkinleştir.")
    parser.add_argument("--motion-trial", action="store_true", help="Kısa, iki yönlü dikey kaydırma karşılaştırması.")
    parser.add_argument("--trace-ocr", action="store_true")
    parser.add_argument("--require-masked", action="store_true")
    parser.add_argument("--resolution", type=int, choices=(720, 1080), default=720)
    parser.add_argument("--stream", type=float, help="Yaklaşık 30 FPS sentetik kaydırmanın süresi (saniye).")
    parser.add_argument("--profile", action="store_true", help="Bileşenlerin hesaplama sürelerini kaydet.")
    parser.add_argument("--prewarm", action="store_true", help="Ekran yakalamadan önce GPU modelini arkada hazırla.")
    parser.add_argument("--release-controls", action="store_true")
    parser.add_argument("--soak", type=float)
    parser.add_argument("--screenshot", type=Path)
    raise SystemExit(run(parser.parse_args()))
