import argparse
import sys
from dataclasses import replace
from time import perf_counter, sleep

import cv2
from mss import MSS, ScreenShotError
from mss.models import Monitor

from capture import capture_bgr, capture_region, capture_source, select_monitor
from change_detection import ChangeDetector
from config import DEFAULTS, OCR_DEFAULTS, SENSITIVE_DEFAULTS, AppConfig, OcrConfig, SensitiveConfig
from masking import DEFAULT_MASKED_STATUSES, MaskPolicy
from metrics import FpsMeter, FrameMetrics
from ocr_worker import OcrWorker, Scan
from preview import MASKED_WINDOW_TITLE, open_preview, show_masked_preview, show_preview
from safe_frame import CaptureSource, SafeFrameManager, SafeOutput
from sensitive import SensitiveResult, analyze_sensitive
from sensitive_rules import Status


def parse_args(argv: list[str] | None = None, *, gui_default: bool = False) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SensitiveScreenGuard yerel ekran analizi")
    parser.add_argument("--list-monitors", action="store_true", help="Monitör numaralarını göster.")
    parser.add_argument("--monitor", type=int, default=DEFAULTS.monitor,
                        help="Yakalama monitörü. Varsayılan birincil monitördür.")
    parser.add_argument("--region", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="Monitöre göre piksel cinsinden yakalama bölgesi.")
    parser.add_argument("--preview-monitor", type=int, help="Önizleme monitörünün numarası.")
    parser.add_argument("--preview-position", type=int, nargs=2, metavar=("X", "Y"),
                        help="Önizlemenin masaüstündeki piksel konumu.")
    parser.add_argument("--fps", type=int, default=argparse.SUPPRESS, help="Hedef FPS.")
    parser.add_argument("--threshold", type=int, default=DEFAULTS.detection.pixel_threshold,
                        help="Piksel farkı eşiği (0-255).")
    parser.add_argument("--min-area", type=int, default=DEFAULTS.detection.min_area,
                        help="Bölgede gerekli en az değişen piksel alanı (orijinal ölçekte).")
    parser.add_argument("--kernel-size", type=int, default=DEFAULTS.detection.kernel_size,
                        help="Analiz görüntüsünde morfolojik çekirdeğin tek sayı kenar uzunluğu.")
    parser.add_argument("--scale", type=float, default=DEFAULTS.detection.analysis_scale,
                        help="Analiz ölçeği (0 < ölçek <= 1).")
    parser.add_argument("--frames", type=int, help="Bu sayıda kareden sonra çık.")
    parser.add_argument("--no-preview", action="store_true", help="Yalnızca ölçüm için çalıştır.")
    parser.add_argument("--ocr", action="store_true", help="Manuel OCR önizlemesini etkinleştir.")
    parser.add_argument("--ocr-preprocess", choices=("original", "gray", "otsu"),
                        default=OCR_DEFAULTS.preprocessing, help="OCR ön işleme yöntemi.")
    parser.add_argument("--ocr-scale", type=float, default=OCR_DEFAULTS.scale, help="OCR giriş ölçeği (0,5–4).")
    parser.add_argument("--ocr-padding", type=int, default=OCR_DEFAULTS.padding,
                        help="Bölgesel OCR için piksel cinsinden bağlam payı.")
    parser.add_argument("--sensitive", action="store_true", help="OCR ve hassas bölge önizlemesini aç.")
    parser.add_argument("--sensitive-padding", type=int, default=argparse.SUPPRESS,
                        help="Hassas bölge kutusuna eklenecek piksel payı.")
    parser.add_argument("--masked", action="store_true", help="Otomatik maskeleme önizlemesini aç.")
    parser.add_argument("--gui", action="store_true", default=gui_default,
                        help="Kontrol ve paylaşılabilir görüntü pencerelerini aç.")
    parser.add_argument("--full-ocr", action="store_true", default=argparse.SUPPRESS,
                        help="GUI'de her iş için tam OCR kullan.")
    parser.add_argument("--full-interval", type=float, default=30, help="GUI tam tarama aralığı (saniye).")
    parser.add_argument("--max-ocr-regions", type=int, default=8, help="GUI OCR bölgesi üst sınırı.")
    parser.add_argument("--max-ocr-area", type=float, default=0.40, help="GUI bölgesel OCR alan oranı üst sınırı.")
    parser.add_argument("--mask-invalid", action="store_true", default=argparse.SUPPRESS,
                        help="Geçersiz adayları da maskele.")
    args = parser.parse_args(argv)
    profile_defaults = {"fps": DEFAULTS.target_fps, "sensitive_padding": SENSITIVE_DEFAULTS.padding,
                        "full_ocr": False, "mask_invalid": False}
    args.explicit_profile_options = frozenset(profile_defaults.keys() & vars(args).keys())
    for name, default in profile_defaults.items():
        vars(args).setdefault(name, default)
    if args.frames is not None and args.frames < 1:
        parser.error("--frames pozitif olmalı.")
    if args.sensitive:
        args.ocr = True
    if args.gui and (args.ocr or args.masked or args.no_preview or args.list_monitors or args.frames is not None):
        parser.error("--gui ayrı bir çalışma modudur.")
    if args.masked and (args.ocr or args.no_preview):
        parser.error("--masked ayrı bir önizleme modudur. --ocr, --sensitive veya --no-preview ile birleşmez.")
    if args.no_preview and args.ocr:
        parser.error("Manuel OCR için önizleme penceresi açık olmalı.")
    if args.mask_invalid and not (args.masked or args.gui):
        parser.error("--mask-invalid için --masked veya --gui gerekli.")
    return args


def app_config(args: argparse.Namespace) -> AppConfig:
    return AppConfig(args.fps, args.monitor, replace(
        DEFAULTS.detection, pixel_threshold=args.threshold, min_area=args.min_area,
        kernel_size=args.kernel_size, analysis_scale=args.scale,
    ))


def report_ocr(scan: Scan) -> None:
    result = scan.result
    mode = "bolge" if scan.regional else "tam"
    fields = [f"OCR #{scan.frame_id} {mode}", f"durum {result.error or 'ok'}",
              f"{len(result.texts)} metin", f"{result.elapsed_ms:.2f} ms",
              f"tahmin {result.prediction_ms:.2f} ms"]
    if result.model_load_ms is not None:
        fields.append(f"model {result.model_load_ms:.2f} ms")
    if result.first_prediction_ms is not None:
        fields.append(f"ilk tahmin {result.first_prediction_ms:.2f} ms")
    if scan.capture_fps is not None:
        fields.append(f"yakalama {scan.capture_fps:.2f} FPS")
    sizes = ", ".join(f"{w}x{h}" for w, h in result.input_sizes)
    if sizes:
        fields.append(f"girdi {sizes}")
    print(" | ".join(fields), flush=True)


def preview_target(desktop: MSS, monitor: Monitor, number: int | None) -> Monitor:
    if number is not None:
        return select_monitor(desktop, number)
    return next((other for other in desktop.monitors[1:] if other != monitor), monitor)


def current_source(number: int | None, crop: tuple[int, int, int, int] | None) -> tuple[CaptureSource, Monitor]:
    # MSS caches monitor geometry for the life of an instance.
    with MSS() as discovery:
        monitor = select_monitor(discovery, number)
        region = capture_region(monitor, crop)
    return capture_source(monitor, region, number), region


def report_masked(output: SafeOutput, fps: float | None) -> None:
    metrics = output.metrics
    if metrics is None or output.frame_id is None:
        return
    capture_rate = f"{fps:.2f}" if fps is not None else "--"
    update = (f"{metrics.update_ms:.2f} ms ({1000 / metrics.update_ms:.3f} Hz)"
              if metrics.update_ms is not None and metrics.update_ms > 0 else "--")
    width, height = output.image.shape[1::-1]
    print(f"Maskeli #{output.frame_id} | {width}x{height} | {metrics.mask_count} maske | "
          f"tespit {metrics.detection_ms:.2f} ms | maskeleme {metrics.mask_ms:.2f} ms | "
          f"uretim {metrics.production_ms:.2f} ms | OCR dahil {metrics.total_ms:.2f} ms | "
          f"guncelleme {update} | yakalama {capture_rate} FPS", flush=True)


def run_masked_capture(desktop: MSS, config: AppConfig, args: argparse.Namespace) -> None:
    monitor = select_monitor(desktop, config.monitor)
    crop = tuple(args.region) if args.region else None
    region = capture_region(monitor, crop)
    target = preview_target(desktop, monitor, args.preview_monitor)
    position = tuple(args.preview_position) if args.preview_position else None
    ocr_config = OcrConfig(args.ocr_preprocess, args.ocr_scale, args.ocr_padding)
    statuses = DEFAULT_MASKED_STATUSES | {Status.INVALID} if args.mask_invalid else DEFAULT_MASKED_STATUSES
    policy = MaskPolicy(statuses, args.sensitive_padding)
    manager = SafeFrameManager(capture_source(monitor, region, config.monitor), policy, ocr_scale=ocr_config.scale)
    worker = OcrWorker(ocr_config)
    fps_meter = FpsMeter()
    capture_fps = None
    frame_period = 1 / config.target_fps
    frame_id = 0
    retry_at = 0.0
    try:
        open_preview(target, position, title=MASKED_WINDOW_TITLE)
        if not show_masked_preview(manager.output(), capture_fps, target):
            return
        while args.frames is None or frame_id < args.frames:
            started = perf_counter()
            frame = None
            try:
                source, region = current_source(config.monitor, crop)
            except (ValueError, OSError, ScreenShotError):
                manager.change_source(None)
                manager.fail("kaynak")
            else:
                manager.change_source(source)
                try:
                    capture_started = perf_counter()
                    frame = capture_bgr(desktop, region)
                except (OSError, cv2.error, ScreenShotError):
                    manager.fail("yakalama")

            captured = perf_counter()
            if frame is not None:
                frame_id += 1
                capture_fps = fps_meter.measure(captured)
            completed = worker.poll(frame_id, captured)
            if frame is not None:
                if completed is not None:
                    if manager.complete(completed):
                        report_masked(manager.output(), capture_fps)
                    else:
                        failure = manager.output().failure or "kare kimligi veya OCR kapsami"
                        print(f"Maskeli cikti beklemede | {failure}", flush=True)
                        retry_at = captured + 0.5
                elif not worker.busy and captured >= retry_at:
                    plan = manager.plan(frame) if manager.retry_pending else None
                    if manager.queue(frame_id, capture_started, plan=plan):
                        submitted = (worker.submit(frame_id, captured, frame, evidence=plan.evidence)
                                     if plan and plan.evidence else worker.submit(frame_id, captured, frame))
                        if submitted:
                            manager.begin(frame_id)
                        else:
                            manager.fail("OCR")
            del completed, frame

            if not show_masked_preview(manager.output(), capture_fps, target) or frame_id == args.frames:
                break
            remaining = frame_period - (perf_counter() - started)
            if remaining > 0:
                sleep(remaining)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        worker.close()


def run_capture(desktop: MSS, config: AppConfig, args: argparse.Namespace) -> None:
    monitor = select_monitor(desktop, config.monitor)
    region = capture_region(monitor, tuple(args.region) if args.region else None)
    detector = ChangeDetector(config.detection)
    fps_meter = FpsMeter()
    frame_period = 1 / config.target_fps
    frame_count = 0
    metrics: FrameMetrics | None = None
    worker = None
    if args.ocr:
        worker = OcrWorker(OcrConfig(args.ocr_preprocess, args.ocr_scale, args.ocr_padding))
    sensitive_config = SensitiveConfig(args.sensitive_padding) if args.sensitive else None
    snapshot: Scan | None = None
    sensitive_snapshot: SensitiveResult | None = None
    recent_regions = []
    show_result = False
    ocr_status = "OCR hazir | O: tam   R: bolge   L: canli" if worker else ""

    def handle_ocr_key(key: int) -> None:
        nonlocal snapshot, sensitive_snapshot, show_result, ocr_status
        if key in (ord("l"), ord("L")):
            snapshot, sensitive_snapshot, show_result = None, None, False
            ocr_status = "OCR hazir | O: tam   R: bolge"
        elif worker is not None and not worker.busy and key in (ord("o"), ord("O"), ord("r"), ord("R")):
            regional = key in (ord("r"), ord("R"))
            if regional and not recent_regions:
                snapshot, sensitive_snapshot = None, None
                ocr_status = "OCR: degisen bolge yok | O: tam"
                return
            if worker.submit(frame_count, captured, frame, recent_regions if regional else None):
                snapshot, sensitive_snapshot, show_result = None, None, True

    try:
        if not args.no_preview:
            preview_monitor = preview_target(desktop, monitor, args.preview_monitor)
            position = tuple(args.preview_position) if args.preview_position else None
            open_preview(preview_monitor, position)

        while args.frames is None or frame_count < args.frames:
            started = perf_counter()
            frame = capture_bgr(desktop, region)
            captured = perf_counter()
            result = detector.analyze(frame)
            analyzed = perf_counter()
            metrics = FrameMetrics(
                capture_ms=(captured - started) * 1000,
                comparison_ms=(analyzed - captured) * 1000,
                total_ms=(analyzed - started) * 1000,
                fps=fps_meter.measure(captured),
                region_count=len(result.regions),
                changed_ratio=result.changed_ratio,
            )
            frame_count += 1

            if worker is not None:
                if frame_count > 1 and result.regions:
                    recent_regions = result.regions
                completed = worker.poll(frame_count, captured)
                if completed is not None:
                    report_ocr(completed)
                    error = completed.result.error
                    if error:
                        message = {
                            "models_missing": "model dosyalari eksik (README)",
                            "init": "model baslatilamadi",
                            "prediction": "tarama basarisiz",
                            "worker": "OCR sureci durdu",
                        }[error]
                        ocr_status = f"OCR hatasi: {message} | O: tekrar"
                    elif show_result:
                        snapshot = completed
                        ocr_status = (f"OCR kare #{completed.frame_id} | {len(completed.result.texts)} metin"
                                      f" | {completed.result.elapsed_ms:.1f} ms | L: canli")
                        if sensitive_config is not None:
                            height, width = completed.image.shape[:2]
                            sensitive_snapshot = analyze_sensitive(completed.frame_id, completed.result,
                                                                   (width, height), sensitive_config, image=completed.image)

            if not args.no_preview:
                status = "OCR calisiyor | Yakalama devam ediyor" if worker and worker.busy else ocr_status
                polygons = tuple(text.polygon for text in snapshot.result.texts) if snapshot else ()
                if not show_preview(snapshot.image if snapshot else frame, [] if snapshot else result.regions,
                                    metrics, preview_monitor, ocr_status=status, text_polygons=polygons,
                                    sensitive=sensitive_snapshot, frame_id=snapshot.frame_id if snapshot else frame_count,
                                    handle_key=handle_ocr_key if worker else None):
                    break
            if frame_count == args.frames:
                break
            remaining = frame_period - (perf_counter() - started)
            if remaining > 0:
                sleep(remaining)
    except KeyboardInterrupt:
        pass
    finally:
        if not args.no_preview:
            cv2.destroyAllWindows()
        if worker is not None:
            worker.close()

    if metrics is not None:
        fps = f"{metrics.fps:.1f}" if metrics.fps is not None else "--"
        print(f"{frame_count} kare | {region['width']}x{region['height']} | FPS {fps} | "
              f"son kare {metrics.total_ms:.2f} ms (yakalama {metrics.capture_ms:.2f}, "
              f"karşılaştırma {metrics.comparison_ms:.2f}) | "
              f"{metrics.region_count} bölge | değişim %{metrics.changed_ratio * 100:.2f}")


def main() -> int:
    args = parse_args()
    try:
        config = app_config(args)
        if args.gui:
            from gui import run_gui

            return run_gui(config, args)
        with MSS() as desktop:
            if args.list_monitors:
                primary = select_monitor(desktop, None)
                for number, monitor in enumerate(desktop.monitors[1:], start=1):
                    mark = " (birincil)" if monitor == primary else ""
                    print(f"{number}: {monitor['width']}x{monitor['height']} "
                          f"({monitor['left']}, {monitor['top']}){mark}")
            elif args.masked:
                run_masked_capture(desktop, config, args)
            else:
                run_capture(desktop, config, args)
        return 0
    except (ScreenShotError, cv2.error, ValueError, OSError) as error:
        print(f"SensitiveScreenGuard: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
