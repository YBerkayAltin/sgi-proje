"""Measure exact project models on the annotated synthetic sets."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

sys.path.append(str(Path(__file__).resolve().parent / ".venv/Lib/site-packages"))
from bench_common import HERE, RESULTS, ROOT, Monitor

os.environ.update(PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True", HF_HUB_OFFLINE="1",
                  PADDLE_PDX_CACHE_HOME=str(HERE / ".paddlex-cache"))

import numpy as np
from PIL import Image

from ocr import DETECTION_MODEL, MODEL_ROOT, RECOGNITION_MODEL, OcrEngine
from ocr_worker import Scan
from robustness import motion, normalize, run, scaled_scene, typography
from stage8_benchmark import existing, new_scenes


def stage8_eval():
    dataset = ROOT / "stage8_dataset"
    entries = {entry["file"]: entry for entry in json.loads((dataset / "annotations.json").read_text("utf-8"))}
    for scene in new_scenes("eval"):
        name = scene.name + ".png"
        assert entries[name]["expected"] == json.loads(json.dumps([vars(item) for item in scene.gold]))
        with Image.open(dataset / name) as image:
            assert np.array_equal(np.asarray(image), np.asarray(scene.image))
        yield scene


class Engine:
    def __init__(self, device, threads, batch):
        self.device, self.threads, self.batch = device, threads, batch
        self.engine = OcrEngine(loader=self.load)
        self.sections = {}
        self.error = None

    def load(self):
        try:
            import paddle
            from paddleocr import PaddleOCR

            gpu = self.device.startswith("gpu")
            assert paddle.is_compiled_with_cuda() == gpu
            if gpu:
                paddle.set_device(self.device)
            self.info = {"paddle_version": paddle.__version__, "installed_in": str(Path(paddle.__file__).parent),
                         "compiled_with_cuda": gpu, "cuda_runtime": paddle.version.cuda() if gpu else None,
                         "cudnn": paddle.version.cudnn() if gpu else None,
                         "device_name": paddle.device.cuda.get_device_name(0) if gpu else None,
                         "compute_capability": paddle.device.cuda.get_device_capability(0) if gpu else None}
            self.sync = paddle.device.cuda.synchronize if gpu else lambda: None
            pipeline = PaddleOCR(
                device=self.device, engine="paddle_static", cpu_threads=self.threads, enable_mkldnn=False,
                text_detection_model_name=DETECTION_MODEL,
                text_detection_model_dir=str(MODEL_ROOT / f"{DETECTION_MODEL}_infer"),
                text_recognition_model_name=RECOGNITION_MODEL,
                text_recognition_model_dir=str(MODEL_ROOT / f"{RECOGNITION_MODEL}_infer"),
                text_recognition_batch_size=self.batch, use_doc_orientation_classify=False,
                use_doc_unwarping=False, use_textline_orientation=False,
            )
            internal = pipeline.paddlex_pipeline._pipeline
            for section, attribute in (("detection_ms", "text_det_model"), ("recognition_ms", "text_rec_model")):
                setattr(internal, attribute, self.timed(getattr(internal, attribute), section))
            self.sync()
            return self.timed(pipeline.predict, "synchronized_prediction_ms")
        except Exception:
            self.error = traceback.format_exc()
            raise

    def timed(self, fn, section):
        def call(*args, **kwargs):
            self.sync()
            began = perf_counter()
            try:
                return list(fn(*args, **kwargs))
            except Exception:
                self.error = traceback.format_exc()
                raise
            finally:
                self.sync()
                self.sections[section] = self.sections.get(section, 0.) + (perf_counter() - began) * 1000
        return call

    def scan(self, frame, regions=None, *, prepared=False):
        self.sections.clear()
        started = perf_counter()
        result = self.engine.scan(frame, regions, prepared=prepared)
        if result.error:
            raise RuntimeError(f"{result.error}\n{self.error or ''}")
        elapsed = (perf_counter() - started) * 1000
        return result, {
            "wall_ms": elapsed, "ocr_ms": result.elapsed_ms, "load_ms": result.model_load_ms,
            "first_prediction_ms": result.first_prediction_ms, "input_sizes": result.input_sizes,
            "regions": result.regions, **self.sections,
            "blocks": [{"text_sha256": sha256(normalize(x.text).encode()).hexdigest(), "bounds": x.bounds,
                        "confidence": x.confidence} for x in result.texts],
        }


class ReplayWorker:
    def __init__(self, engine, log):
        self.engine, self.log = engine, log

    def submit(self, ident, captured, image, regions, *, prepared):
        self.pending = ident, captured, image, regions, prepared
        return True

    def poll(self, ident, captured):
        queued, _, image, regions, prepared = self.pending
        started = perf_counter()
        result, data = self.engine.scan(image, regions, prepared=prepared)
        finished = perf_counter()
        self.log({"type": "replay_scan", "id": queued, **data})
        return Scan(queued, image, regions is not None, result, None, started, finished)


def inputs():
    stage7 = list(existing("eval", motion("eval")))
    fonts = list(existing("eval", (*typography("eval"), scaled_scene("eval"))))
    stage8 = list(stage8_eval())
    start = stage8[0].pixels()
    desktop = np.full((1080, 1920, 3), 235, np.uint8)
    desktop[:start.shape[0], :start.shape[1]] = start
    wrapped = next(scene for scene in stage7 if scene.name == "eval-resize")
    small = next(scene for scene in fonts if scene.font_details["px"] == 10)
    low = next(scene for scene in fonts if scene.theme == "low" and scene.font_details["px"] == 16)
    long = next(scene for scene in stage7 if scene.name == "eval-type")
    cases = {
        "full_hd": (desktop, None),
        "one_small_region": (start, ((30, 75, 480, 48),)),
        "multi_region": (start, ((30, 75, 480, 48), (540, 75, 475, 48), (30, 320, 480, 50))),
        "long_text": (long.pixels(), None), "small_text": (small.pixels(), None),
        "low_contrast": (low.pixels(), None), "multiline_iban": (wrapped.pixels(), None),
        "labeled_api_key": (stage8[-2].pixels(), None),
    }
    return cases, (("stage7_motion", stage7), ("stage8_new", stage8), ("stage7_fonts", fonts))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu:0"), required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--name", required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    cases, sets = inputs()
    engine = Engine(args.device, args.threads, args.batch)
    with (RESULTS / f"ocr_{args.name}.jsonl").open("w", encoding="utf-8") as file:
        def log(data):
            print(json.dumps(data, ensure_ascii=True), file=file, flush=True)

        log({"type": "settings", **vars(args), "numpy": np.__version__})
        try:
            with Monitor() as monitor:
                _, cold = engine.scan(*cases["full_hd"], prepared=True)
                log({"type": "cold", **cold, "runtime": engine.info})
            log({"type": "cold_resources", **monitor.data})
            for case, (image, regions) in cases.items():
                if args.repeat == 0:
                    break
                engine.scan(image, regions, prepared=True)
                with Monitor() as monitor:
                    for repetition in range(args.repeat):
                        _, data = engine.scan(image, regions, prepared=True)
                        log({"type": "warm", "case": case, "repeat": repetition, **data})
                log({"type": "warm_resources", "case": case, **monitor.data})
            if args.replay:
                for case, scenes in sets:
                    for regional in ((False,) if case == "stage7_fonts" else (False, True)):
                        log({"type": "replay_settings", "case": case, "regional": regional})
                        worker = ReplayWorker(engine, log)
                        with redirect_stdout(file):
                            run(worker, scenes, regional, case + ("_region" if regional else "_full"))
                        file.flush()
            log({"type": "complete"})
        except Exception:
            log({"type": "error", "detail": traceback.format_exc()})
            raise


if __name__ == "__main__":
    main()
