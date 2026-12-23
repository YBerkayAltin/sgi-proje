from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
import logging
import multiprocessing as mp
from multiprocessing import shared_memory, spawn
from multiprocessing.context import SpawnContext, SpawnProcess
import os
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter

import cv2
import numpy as np

from change_detection import Rectangle
from config import OcrConfig
from ocr import Image, OcrEngine, OcrResult, OcrText
from rapid_adapter import set_cuda_cache
from regional import contains, region_view, translate, translate_text
from sensitive import cover
from visual_pii import MODEL, VisualDetector, VisualResult
from visual_yolo import YOLO_MODEL as YOLO_MODEL_PATH, YoloDetector, YoloResult


@dataclass(frozen=True)
class Scan:
    frame_id: int
    image: Image = field(repr=False)
    regional: bool
    result: OcrResult
    capture_fps: float | None
    started_at: float | None = None
    finished_at: float | None = None
    visual: VisualResult | None = None
    evidence_texts: tuple[OcrText, ...] = ()
    evidence_regions: tuple[Rectangle, ...] = ()
    evidence_ms: float = 0.0
    owns_image: bool = False
    yolo: YoloResult | None = None


@dataclass(frozen=True)
class _ShmFrame:
    name: str
    shape: tuple[int, ...]
    dtype_str: str


_SHM_MIN_BYTES = 512 * 1024  # Use shared_memory IPC for frames >= 512 KiB (720p/1080p).


@dataclass(frozen=True)
class OcrReply:
    frame_id: int
    result: OcrResult
    started_at: float | None = None
    gpu_name: str | None = None
    visual: VisualResult | None = None
    evidence_texts: tuple[OcrText, ...] = ()
    evidence_regions: tuple[Rectangle, ...] = ()
    evidence_ms: float = 0.0
    yolo: YoloResult | None = None


_engine: OcrEngine | None = None
_visual: VisualDetector | None = None
_yolo: YoloDetector | None = None
_worker_shm: shared_memory.SharedMemory | None = None
_worker_shm_name: str | None = None
# Each OCR process accepts one frame at a time. The executor starts its
# threads lazily, and every submitted scan is joined before returning.
_screen_detector = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sgi-screen")
_qr_detector = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sgi-qr")
_loading = None
_spawn_lock = Lock()
_log = logging.getLogger(__name__)
OCR_JOB_TIMEOUT = 90
OCR_READY_TIMEOUT = 12
OCR_CPU_FULL_TIMEOUT = 30
RAPID_WARMUP_TIMEOUT = 210


def _local_python(directory: str, variable: str) -> Path | None:
    if sys.platform != "win32":
        return None
    default = Path(__file__).resolve().parent / directory / "Scripts/python.exe"
    try:
        executable = Path(os.environ.get(variable) or default).resolve()
        return executable if executable.is_file() else None
    except (OSError, RuntimeError, ValueError):
        return None


def gpu_python() -> Path | None:
    return _local_python(".venv-gpu", "SSG_GPU_PYTHON")


def rapid_python() -> Path | None:
    return _local_python(".venv-rapid", "SSG_RAPID_PYTHON")


class _OcrProcess(SpawnProcess):
    executable: Path | None = None

    def _Popen(self, process):
        # Match stdlib Windows venv spawning. Duplicated handles must target the
        # interpreter itself and survive the launch without a venv redirector process.
        with _spawn_lock:
            previous = os.fsdecode(spawn.get_executable())
            launcher = "__PYVENV_LAUNCHER__"
            old_launcher = os.environ.get(launcher)
            try:
                if self.executable is not None:
                    mp.set_executable(sys._base_executable)
                    os.environ[launcher] = str(self.executable)
                return super()._Popen(process)
            finally:
                mp.set_executable(previous)
                if self.executable is not None:
                    if old_launcher is None:
                        os.environ.pop(launcher, None)
                    else:
                        os.environ[launcher] = old_launcher


class _OcrContext(SpawnContext):
    def __init__(self, executable: Path | None):
        self.executable = executable
        self.process: _OcrProcess | None = None

    def Process(self, *args, **kwargs):
        self.process = _OcrProcess(*args, **kwargs)
        self.process.executable = self.executable
        return self.process


def _init_process(config: OcrConfig, executable: Path | None = None, loading=None) -> None:
    global _engine, _loading
    _loading = loading
    if config.visual and MODEL.is_file():
        set_cuda_cache(MODEL.parent)
    if config.yolo and YOLO_MODEL_PATH.is_file():
        set_cuda_cache(YOLO_MODEL_PATH.parent)
        # Limit CPU contention between OpenCV face/QR scans and GPU OCR.
        # Only the isolated worker changes its OpenCV pool, never the GUI.
        cv2.setNumThreads(min(4, cv2.getNumThreads()))
    if executable is not None:
        root = executable.parent.parent
        if Path(sys.prefix).resolve() != root:
            raise RuntimeError("Ayrı GPU Python ortamı başlatılamadı.")
        packages = root / "Lib/site-packages"
        package = "rapidocr" if config.device == "rapid" else "paddle"
        if not (packages / package / "__init__.py").is_file():
            raise RuntimeError(f"GPU ortamında {package} bulunamadı.")
        # multiprocessing spawn restores the parent's sys.path before the initializer runs.
        sys.path.insert(0, str(packages))
    _engine = OcrEngine(config, skip_blank_regions=True)


def _scan_visual(frame_id: int, image: Image) -> VisualResult:
    global _visual
    try:
        if _visual is None:
            set_cuda_cache(MODEL.parent)
            _visual = VisualDetector()
        return _visual.scan(frame_id, image)
    except Exception as error:
        _log.warning("Görsel PII taraması başarısız (frame=%s): %s", frame_id, type(error).__name__, exc_info=True)
        return VisualResult(frame_id, image.shape[1::-1], error=type(error).__name__)


def _scan_yolo(frame_id: int, image: Image, regional: bool = False) -> YoloResult:
    global _yolo
    try:
        if _yolo is None:
            set_cuda_cache(YOLO_MODEL_PATH.parent)
            _yolo = YoloDetector()
        # Screen protection only consumes bounding boxes; skip segmentation mask decoding.
        return _yolo.scan(frame_id, image, include_masks=False, qr_executor=_qr_detector)
    except Exception as error:
        _log.warning("YOLO görsel taraması başarısız (frame=%s): %s", frame_id, type(error).__name__, exc_info=True)
        return YoloResult(frame_id, image.shape[1::-1], error=type(error).__name__)


def _open_worker_shm(frame: _ShmFrame) -> Image:
    global _worker_shm, _worker_shm_name
    if _worker_shm is None or _worker_shm_name != frame.name:
        if _worker_shm is not None:
            try:
                _worker_shm.close()
            except Exception:
                pass
        _worker_shm = shared_memory.SharedMemory(name=frame.name)
        _worker_shm_name = frame.name
    return np.ndarray(frame.shape, dtype=np.dtype(frame.dtype_str), buffer=_worker_shm.buf)


def _scan(frame_id: int, image: Image | _ShmFrame, regions: tuple[Rectangle, ...] | None,
          *, prepared: bool = False, visual: bool | None = None,
          yolo: bool | None = None,
          evidence: tuple[Rectangle, ...] = ()) -> tuple[OcrReply, float]:
    assert _engine is not None
    if isinstance(image, _ShmFrame):
        image = _open_worker_shm(image)
    visual = False  # Ignore legacy per-scan RF-DETR requests.
    if yolo is None:
        yolo = _engine.config.yolo
    started = perf_counter()
    # Load models serially: initializers change DLL paths and import packages.
    parallel = yolo and _yolo is not None and getattr(_engine, "has_predicted", False)
    pending = _screen_detector.submit(_scan_yolo, frame_id, image, regions is not None) if parallel else None
    try:
        reply = _scan_text(frame_id, image, regions, prepared, visual, evidence, started)
    finally:
        # Never allow a failed OCR job to leave work running on the next frame.
        yolo_result = pending.result() if pending is not None else None
    if yolo and reply.result.error is None:
        if pending is None:
            yolo_result = _scan_yolo(frame_id, image)
        reply = replace(reply, yolo=yolo_result)
    return reply, perf_counter()


def _scan_text(frame_id, image, regions, prepared, visual, evidence, started) -> OcrReply:
    assert _engine is not None
    result = _engine.scan(image, regions, prepared=True) if prepared else _engine.scan(image, regions)
    evidence_texts = ()
    evidence_regions = ()
    evidence_ms = 0.0
    if evidence and result.error is None and regions is None:
        context = _engine.scan(image, evidence)
        if context.error is None:
            evidence_texts = tuple(block for block in context.texts if any(contains(box, block.bounds) for box in evidence))
            if context.regions and all(any(contains(actual, requested) for actual in context.regions)
                                       for requested in evidence):
                evidence_regions = evidence
        evidence_ms = context.elapsed_ms
        result = replace(result, elapsed_ms=result.elapsed_ms + evidence_ms)
    visual_result = _scan_visual(frame_id, image) if visual and result.error is None else None
    return OcrReply(frame_id, result, started, visual=visual_result, evidence_texts=evidence_texts,
                    evidence_regions=evidence_regions, evidence_ms=evidence_ms)


def _scan_crop(frame_id: int, image: Image, regions: tuple[Rectangle, ...],
               origin: tuple[int, int], *, yolo: bool = False) -> tuple[OcrReply, float]:
    dx, dy = origin
    local_regions = tuple(translate(box, (-dx, -dy)) for box in regions)
    reply, finished = _scan(frame_id, image, local_regions, prepared=True, visual=False, yolo=yolo)
    result = replace(reply.result, texts=tuple(translate_text(text, origin) for text in reply.result.texts),
                     regions=(tuple(translate(box, origin) for box in reply.result.regions)
                              if reply.result.regions is not None else None))
    return replace(reply, result=result), finished



def _warm_gpu(visual: bool, yolo: bool = False) -> tuple[OcrReply, float]:
    # Run OCR and optional visual/YOLO models on local synthetic input before accepting screen work.
    assert _engine is not None
    name = "CUDA:0"
    if _engine.config.device != "rapid":
        import paddle

        name = paddle.device.cuda.get_device_name(0)
    if _loading is not None:
        _loading.set()
    image = np.full((112, 512, 3), 255, np.uint8)
    cv2.putText(image, "SensitiveScreenGuard", (18, 68), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    reply, finished = _scan(-1, image, None, visual=visual, yolo=yolo)
    result = replace(reply.result, texts=(), error=reply.result.error or (None if reply.result.texts else "init"))
    return OcrReply(-1, result, reply.started_at, name, reply.visual, yolo=reply.yolo), finished


class OcrWorker:
    def __init__(self, config: OcrConfig):
        self.config = config
        self.executable = (rapid_python() if config.device == "rapid" else
                           gpu_python() if config.device != "cpu" else None)
        self.device = "gpu" if self.executable else "cpu"
        self.fallback = config.device != "cpu" and self.device == "cpu"
        self.ready = self.device == "cpu"
        self.loading = mp.get_context("spawn").Event() if self.executable else None
        self.model_state = "waiting"
        self.gpu_name = None
        self.warm_result = None
        self.warm_elapsed_ms = None
        self.context: _OcrContext | None = None
        self.executor: ProcessPoolExecutor | None = None
        self.future: Future[tuple[OcrReply, float]] | None = None
        self.image: Image | None = None
        self.waiting_for_visual = False
        self.visual_ready = False
        self.waiting_for_yolo = False
        self.yolo_ready = False
        self._shm: shared_memory.SharedMemory | None = None
        self._shm_capacity: int = 0

    @property
    def busy(self) -> bool:
        return self.future is not None

    @property
    def preparing(self) -> bool:
        return self.device == "gpu" and not self.ready

    def prepare(self) -> None:
        if self.preparing and not self.busy:
            self.frame_id = -1
            self.started = perf_counter()
            self.model_state = "preparing"
            self.waiting_for_visual = self.config.visual
            self.waiting_for_yolo = self.config.yolo
            self._dispatch(_warm_gpu, self.waiting_for_visual, self.waiting_for_yolo)

    def _dispatch(self, operation, *args) -> None:
        executable = self.executable if self.device == "gpu" else None
        device = "rapid" if executable and self.config.device == "rapid" else self.device
        try:
            if self.executor is None:
                self.context = _OcrContext(executable)
                self.executor = ProcessPoolExecutor(max_workers=1, mp_context=self.context,
                                                    initializer=_init_process,
                                                    initargs=(replace(self.config, device=device), executable,
                                                              self.loading if executable else None))
            self.future = self.executor.submit(operation, *args)
        except Exception:
            _log.exception("OCR işçi süreci başlatma/gönderme hatası (device=%s)", device)
            self._reset_process(abort=executable is not None)
            self.future = Future()
            self.future.set_result((OcrReply(self.frame_id, OcrResult(error="worker")), perf_counter()))

    def submit(self, frame_id: int, captured: float, image: Image,
               regions: Sequence[Rectangle] | None = None, *, prepared: bool = False,
               evidence: tuple[Rectangle, ...] = ()) -> bool:
        if self.busy or self.preparing:
            return False
        self.frame_id = frame_id
        self.image = image if (not image.flags.writeable and image.flags.owndata) else image.copy()
        self.regional = regions is not None
        self.started = perf_counter()
        self.last_capture = captured
        self.last_frame_id = frame_id
        if self.model_state in ("waiting", "unavailable"):
            self.model_state = "loading"
        self.waiting_for_visual = self.config.visual
        self.waiting_for_yolo = self.config.yolo
        regions = tuple(regions) if regions is not None else None
        if prepared and regions and not self.waiting_for_visual and not self.waiting_for_yolo and not evidence:
            width, height = self.image.shape[1::-1]
            if all(min(box[2:]) > 0 and contains((0, 0, width, height), box) for box in regions):
                x, y, w, h = envelope = cover(regions)
                if w*h * 4 <= width*height * 3:
                    # Keep the full frame in the parent for approval. Only the crop crosses the pipe.
                    self._dispatch(_scan_crop, frame_id, np.ascontiguousarray(region_view(self.image, envelope)),
                                   regions, (x, y))
                    return True
        payload: Image | _ShmFrame = self.image
        if self.image.nbytes >= _SHM_MIN_BYTES:
            shm_name = self._write_shm(self.image)
            if shm_name is not None:
                payload = _ShmFrame(shm_name, self.image.shape, self.image.dtype.str)
        scan = partial(_scan, prepared=prepared, visual=self.waiting_for_visual,
                       yolo=self.waiting_for_yolo, evidence=evidence)
        self._dispatch(scan, frame_id, payload, regions)
        return True

    def _write_shm(self, image: Image) -> str | None:
        try:
            contiguous = np.ascontiguousarray(image)
            nbytes = contiguous.nbytes
            if nbytes < _SHM_MIN_BYTES:
                return None
            if self._shm is None or self._shm_capacity < nbytes:
                self._close_shm()
                self._shm = shared_memory.SharedMemory(create=True, size=nbytes)
                self._shm_capacity = nbytes
            dest = np.ndarray(contiguous.shape, dtype=contiguous.dtype, buffer=self._shm.buf)
            np.copyto(dest, contiguous)
            return self._shm.name
        except Exception:
            self._close_shm()
            return None

    def _close_shm(self) -> None:
        shm = self._shm
        self._shm = None
        self._shm_capacity = 0
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass

    def poll(self, frame_id: int, captured: float) -> Scan | None:
        if self.future is None:
            return None
        visual_start = self.waiting_for_visual and not self.visual_ready
        yolo_start = self.waiting_for_yolo and not self.yolo_ready
        rapid_start = self.preparing and self.config.device == "rapid"
        if visual_start or yolo_start or rapid_start:
            timeout = RAPID_WARMUP_TIMEOUT
        elif self.model_state != "ready":
            timeout = OCR_JOB_TIMEOUT
        elif self.device == "cpu" and self.image is not None and not self.regional:
            # A full CPU pass, especially with a second context pass, can
            # legitimately outlast the short deadline for warm regional work.
            timeout = OCR_CPU_FULL_TIMEOUT
        else:
            timeout = OCR_READY_TIMEOUT
        timed_out = not self.future.done() and perf_counter() - self.started >= timeout
        if not self.future.done() and not timed_out:
            self.last_capture, self.last_frame_id = captured, frame_id
            return None

        try:
            if timed_out:
                raise TimeoutError("OCR işi zaman aşımına uğradı.")
            reply, finished = self.future.result()
            if not isinstance(reply, OcrReply) or not isinstance(reply.result, OcrResult):
                raise ValueError("OCR yanıtı geçersiz.")
        except Exception:
            _log.exception("OCR işçi yanıtı alınamadı (frame=%s, timeout=%s)", self.frame_id, timed_out)
            self._reset_process(abort=timed_out or self.device == "gpu")
            reply, finished = OcrReply(self.frame_id, OcrResult(error="worker")), perf_counter()
        result = reply.result if reply.frame_id == self.frame_id else OcrResult(error="worker")
        self.future = None
        self.model_state = "ready" if result.error is None else "unavailable"
        if result.error is None and reply.visual is not None and not reply.visual.error:
            self.visual_ready = True
        if result.error is None and reply.yolo is not None and not reply.yolo.error:
            self.yolo_ready = True
        if result.error is not None and self.device == "gpu":
            self._reset_process(abort=True)
            self.device, self.fallback, self.ready = "cpu", True, True
            self.gpu_name = None
        if self.image is None:
            self.warm_result = result
            self.warm_elapsed_ms = (finished - self.started) * 1000
            if result.error is None:
                self.gpu_name = reply.gpu_name
            self.ready = result.error is None or self.fallback
            return None
        if captured <= finished:
            self.last_capture, self.last_frame_id = captured, frame_id
        elapsed = self.last_capture - self.started
        fps = (self.last_frame_id - self.frame_id) / elapsed if elapsed > 0 else None
        self.image.setflags(write=False)
        scan = Scan(reply.frame_id, self.image, self.regional, result, fps, reply.started_at, finished,
                    reply.visual, reply.evidence_texts, reply.evidence_regions, reply.evidence_ms,
                    owns_image=True, yolo=reply.yolo)
        self.image = None
        return scan

    def _reset_process(self, *, abort: bool = False, wait: bool = False) -> None:
        if self.executor is not None:
            process = self.context.process if self.context is not None else None
            try:
                if abort and process is not None and process.pid is not None and process.is_alive():
                    process.terminate()
            finally:
                self.executor.shutdown(wait=wait or abort, cancel_futures=True)
                self.executor = self.context = None
                self.visual_ready = False
                self.yolo_ready = False
        self._close_shm()

    def close(self) -> None:
        self._reset_process(abort=self.busy, wait=True)
        self.future = self.image = None
