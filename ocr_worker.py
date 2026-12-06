from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
import multiprocessing as mp
from multiprocessing import spawn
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
from regional import contains
from visual_pii import MODEL, VisualDetector, VisualResult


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


@dataclass(frozen=True)
class OcrReply:
    frame_id: int
    result: OcrResult
    started_at: float | None = None
    gpu_name: str | None = None
    visual: VisualResult | None = None
    evidence_texts: tuple[OcrText, ...] = ()


_engine: OcrEngine | None = None
_visual: VisualDetector | None = None
_loading = None
_spawn_lock = Lock()
OCR_JOB_TIMEOUT = 90
OCR_READY_TIMEOUT = 12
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
    _engine = OcrEngine(config)


def _scan_visual(frame_id: int, image: Image) -> VisualResult:
    global _visual
    try:
        if _visual is None:
            set_cuda_cache(MODEL.parent)
            _visual = VisualDetector()
        return _visual.scan(frame_id, image)
    except Exception as error:
        return VisualResult(frame_id, image.shape[1::-1], error=type(error).__name__)


def _scan(frame_id: int, image: Image, regions: tuple[Rectangle, ...] | None,
          *, prepared: bool = False, visual: bool | None = None,
          evidence: tuple[Rectangle, ...] = ()) -> tuple[OcrReply, float]:
    assert _engine is not None
    if visual is None:
        visual = _engine.config.visual
    started = perf_counter()
    result = _engine.scan(image, regions, prepared=True) if prepared else _engine.scan(image, regions)
    evidence_texts = ()
    if evidence and result.error is None and regions is None:
        context = _engine.scan(image, evidence)
        if context.error is None:
            evidence_texts = tuple(block for block in context.texts if any(contains(box, block.bounds) for box in evidence))
        result = replace(result, elapsed_ms=result.elapsed_ms + context.elapsed_ms)
    visual_result = _scan_visual(frame_id, image) if visual and result.error is None else None
    return OcrReply(frame_id, result, started, visual=visual_result, evidence_texts=evidence_texts), perf_counter()


def _warm_gpu(visual: bool) -> tuple[OcrReply, float]:
    # Run both OCR models on local synthetic input before accepting screen work.
    assert _engine is not None
    name = "CUDA:0"
    if _engine.config.device != "rapid":
        import paddle

        name = paddle.device.cuda.get_device_name(0)
    if _loading is not None:
        _loading.set()
    image = np.full((112, 512, 3), 255, np.uint8)
    cv2.putText(image, "SensitiveScreenGuard", (18, 68), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    reply, finished = _scan(-1, image, None, visual=visual)
    result = replace(reply.result, texts=(), error=reply.result.error or (None if reply.result.texts else "init"))
    return OcrReply(-1, result, reply.started_at, name, reply.visual), finished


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
            self._dispatch(_warm_gpu, self.waiting_for_visual)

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
            self._reset_process(abort=executable is not None)
            self.future = Future()
            self.future.set_result((OcrReply(self.frame_id, OcrResult(error="worker")), perf_counter()))

    def submit(self, frame_id: int, captured: float, image: Image,
               regions: Sequence[Rectangle] | None = None, *, prepared: bool = False,
               evidence: tuple[Rectangle, ...] = ()) -> bool:
        if self.busy or self.preparing:
            return False
        self.frame_id = frame_id
        self.image = image.copy()
        self.regional = regions is not None
        self.started = self.last_capture = captured
        self.last_frame_id = frame_id
        if self.model_state in ("waiting", "unavailable"):
            self.model_state = "loading"
        self.waiting_for_visual = self.config.visual
        scan = partial(_scan, prepared=prepared, visual=self.waiting_for_visual, evidence=evidence)
        self._dispatch(scan, frame_id, self.image, tuple(regions) if self.regional else None)
        return True

    def poll(self, frame_id: int, captured: float) -> Scan | None:
        if self.future is None:
            return None
        visual_start = self.waiting_for_visual and not self.visual_ready
        rapid_start = self.preparing and self.config.device == "rapid"
        timeout = (RAPID_WARMUP_TIMEOUT if visual_start or rapid_start else
                   OCR_READY_TIMEOUT if self.model_state == "ready" else OCR_JOB_TIMEOUT)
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
            self._reset_process(abort=timed_out or self.device == "gpu")
            reply, finished = OcrReply(self.frame_id, OcrResult(error="worker")), perf_counter()
        result = reply.result if reply.frame_id == self.frame_id else OcrResult(error="worker")
        self.future = None
        self.model_state = "ready" if result.error is None else "unavailable"
        if result.error is None and reply.visual is not None and not reply.visual.error:
            self.visual_ready = True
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
        scan = Scan(reply.frame_id, self.image, self.regional, result, fps, reply.started_at, finished,
                    reply.visual, reply.evidence_texts)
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

    def close(self) -> None:
        self._reset_process(abort=self.busy, wait=True)
        self.future = self.image = None
