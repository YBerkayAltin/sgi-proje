from concurrent.futures import Future
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

import ocr_worker
from config import OcrConfig
from ocr import OcrEngine, OcrResult
from ocr_worker import OcrReply, OcrWorker
from rapid_adapter import CUDA_PROVIDER, RapidPrediction, _cuda_session


def test_worker_transfers_prepared_crop_with_identical_text_and_word_geometry(monkeypatch):
    word = [(3, 4), (18, 4), (18, 16), (3, 16)]
    prediction = {"rec_texts": ("örnek",), "rec_scores": (.9,), "rec_polys": (word,),
                  "text_word": (("örnek",),), "text_word_region": ((word,),)}
    engine = OcrEngine(loader=lambda: lambda _: (prediction,))
    monkeypatch.setattr(ocr_worker, "_engine", engine)
    image = np.full((180, 300, 3), 255, np.uint8)
    regions = ((30, 20, 80, 45), (110, 70, 85, 40))
    expected = engine.scan(image, regions, prepared=True)
    worker = OcrWorker(OcrConfig())

    def dispatch(operation, *args):
        assert args[1].shape == (90, 165, 3)
        worker.future = Future()
        worker.future.set_result(operation(*args))

    monkeypatch.setattr(worker, "_dispatch", dispatch)
    assert worker.submit(1, perf_counter(), image, regions, prepared=True)
    result = worker.poll(1, perf_counter())
    assert result.result.texts == expected.texts
    assert result.result.regions == expected.regions
    assert result.result.input_sizes == expected.input_sizes
    np.testing.assert_array_equal(result.image, image)


def test_rapid_output_preserves_the_full_and_cropped_coordinates():
    predict = RapidPrediction.__new__(RapidPrediction)
    predict.reader = lambda _: SimpleNamespace(txts=("örnek",), scores=(.9,),
                                                boxes=np.array([[(2, 4), (18, 4), (18, 16), (2, 16)]]))
    engine = OcrEngine(OcrConfig(device="rapid", scale=2), loader=lambda: predict)
    image = np.full((32, 60, 3), 255, np.uint8)
    whole = engine.scan(image)
    region = engine.scan(image, [(20, 10, 20, 16)], prepared=True)
    assert whole.texts[0].text == region.texts[0].text == "örnek"
    assert whole.texts[0].confidence == region.texts[0].confidence == .9
    assert whole.texts[0].polygon == ((1, 2), (9, 2), (9, 8), (1, 8))
    assert region.texts[0].polygon == ((21, 12), (29, 12), (29, 18), (21, 18))
    assert region.regions == ((20, 10, 20, 16),)


def test_empty_rapid_result_succeeds_and_malformed_output_is_rejected():
    predict = RapidPrediction.__new__(RapidPrediction)
    predict.reader = lambda _: SimpleNamespace(txts=None, scores=None, boxes=None,
                                                word_results=(("", 1.0, None),))
    engine = OcrEngine(loader=lambda: predict)
    image = np.full((32, 60, 3), 255, np.uint8)
    empty = engine.scan(image)
    assert empty.error is None and not empty.texts
    predict.reader = lambda _: SimpleNamespace(txts=("örnek",), scores=None, boxes=None)
    assert engine.scan(image).error == "prediction"


def test_rapid_repairs_the_measured_api_label_without_editing_its_value_or_other_words():
    predict = RapidPrediction.__new__(RapidPrediction)
    polygon = [(0, 0), (50, 0), (50, 18), (0, 18)]
    predict.reader = lambda _: SimpleNamespace(
        txts=("APl_KEY: Synthetic-APl-Key-42", "APl-KEY", "APl_KEYBOARD: demo"),
        scores=(.9, .9, .9), boxes=[polygon] * 3)
    result, = predict(np.full((30, 60, 3), 255, np.uint8))
    assert result["rec_texts"] == ("API_KEY: Synthetic-APl-Key-42", "API-KEY", "APl_KEYBOARD: demo")
    assert result["rec_polys"] == [polygon] * 3


@pytest.mark.parametrize("providers", [["CPUExecutionProvider"], [CUDA_PROVIDER, "CPUExecutionProvider"]])
def test_cuda_provider_is_required_and_automatic_provider_fallback_is_disabled(providers):
    disabled = []
    session = SimpleNamespace(get_providers=lambda: providers, disable_fallback=lambda: disabled.append(True))

    def start(path, *, sess_options, providers):
        assert path == "test.onnx" and providers[0][0] == CUDA_PROVIDER
        return session

    runtime = SimpleNamespace(InferenceSession=start, SessionOptions=SimpleNamespace,
                              GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99))
    if CUDA_PROVIDER in providers:
        assert _cuda_session(runtime, Path("test.onnx"), None) is session and disabled == [True]
    else:
        with pytest.raises(RuntimeError, match="CUDA"):
            _cuda_session(runtime, Path("test.onnx"), None)
        assert not disabled


@pytest.mark.parametrize("error", ["init", "prediction"])
def test_rapid_worker_rejects_failed_gpu_work_and_loads_paddle_cpu_next(monkeypatch, error):
    environments = []

    class Executor:
        def __init__(self, *, initargs, **_):
            environments.append((initargs[0].device, initargs[1]))

        def submit(self, *_):
            return Future()

        def shutdown(self, **_):
            pass

    rapid = Path("rapid-python.exe")
    monkeypatch.setattr("ocr_worker.rapid_python", lambda: rapid)
    monkeypatch.setattr("ocr_worker.ProcessPoolExecutor", Executor)
    worker = OcrWorker(OcrConfig(device="rapid"))
    image = np.full((12, 20, 3), 255, np.uint8)
    try:
        worker.prepare()
        warm = OcrResult(error="init") if error == "init" else OcrResult()
        worker.future.set_result((OcrReply(-1, warm), perf_counter()))
        assert worker.poll(0, perf_counter()) is None
        if error == "prediction":
            assert worker.submit(1, perf_counter(), image)
            worker.future.set_result((OcrReply(1, OcrResult(error="prediction")), perf_counter()))
            rejected = worker.poll(2, perf_counter())
            assert rejected.frame_id == 1 and rejected.result.error == "prediction"

        assert worker.device == "cpu" and worker.fallback
        assert worker.submit(3, perf_counter(), image)
        assert environments == [("rapid", rapid), ("cpu", None)]
    finally:
        worker.close()
