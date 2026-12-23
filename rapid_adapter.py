import ctypes
import logging
import os
from pathlib import Path
import re


MODELS = ("ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx")
TRT_PROVIDER = "TensorrtExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"
# ONNX Runtime 1.26 Windows CUDA 12 runtime dependencies, with cuBLAS Lt first.
CUDA_DLLS = ("cublasLt64_12.dll", "cublas64_12.dll", "cufft64_11.dll",
             "cudart64_12.dll", "curand64_10.dll", "cudnn64_9.dll")
API_LABEL_CONFUSION = re.compile(r"(?<!\w)APl(?=[ _-]KEY(?:[ \t]*[:=]|[ \t]*\Z))")
_log = logging.getLogger(__name__)


def _trt_options(cache_dir: Path) -> dict[str, object]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    return {
        "trt_fp16_enable": True,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir.resolve()),
    }


def _cuda_session(ort, path: Path, options, *, trt_cache: Path | None = None):
    if options is None:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.enable_mem_pattern = True
        options.enable_cpu_mem_arena = True
    cuda = (CUDA_PROVIDER, {
        "cudnn_conv_algo_search": "HEURISTIC",
        "cudnn_conv_use_max_workspace": "1",
        "arena_extend_strategy": "kSameAsRequested",
    })
    if trt_cache is not None and TRT_PROVIDER in getattr(ort, "get_available_providers", lambda: ())():
        providers = [(TRT_PROVIDER, _trt_options(trt_cache)), cuda]
        try:
            session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
            active = session.get_providers()
            if TRT_PROVIDER in active or CUDA_PROVIDER in active:
                session.disable_fallback()
                return session
        except Exception:
            _log.warning("TensorRT FP16 oturumu açılamadı (%s); CUDAExecutionProvider ile devam ediliyor.",
                         path.name, exc_info=True)
    session = ort.InferenceSession(str(path), sess_options=options, providers=[cuda])
    if CUDA_PROVIDER not in session.get_providers():
        raise RuntimeError("ONNX Runtime CUDA oturumu açılamadı.")
    session.disable_fallback()
    return session


def set_cuda_cache(model_root: Path) -> None:
    if "CUDA_CACHE_PATH" not in os.environ:
        cache = model_root / "cuda-cache"
        cache.mkdir(exist_ok=True)
        os.environ["CUDA_CACHE_PATH"] = str(cache.resolve())


def load_cuda_dlls(model_root: Path):
    set_cuda_cache(model_root)
    paddle_python = Path(os.environ.get("SSG_GPU_PYTHON") or
                         Path(__file__).resolve().parent / ".venv-gpu/Scripts/python.exe")
    libraries = paddle_python.resolve().parent.parent / "Lib/site-packages/nvidia"
    folders = list(libraries.glob("*/bin")) if os.name == "nt" else []
    if folders:
        # cuDNN loads some of its graph and engine DLLs by name during inference.
        os.environ["PATH"] = os.pathsep.join((*map(str, folders), os.environ.get("PATH", "")))
    handles = [os.add_dll_directory(str(path)) for path in folders]
    paths = {path.name: path for folder in folders for path in folder.glob("*.dll")}
    return handles, [ctypes.WinDLL(str(paths[name])) for name in CUDA_DLLS if name in paths]


class RapidPrediction:
    def __init__(self, model_root: Path, *, options=None):
        models = [model_root / name for name in MODELS]
        if not all(path.is_file() for path in models):
            raise FileNotFoundError("Yerel RapidOCR ONNX modelleri eksik.")

        self._libraries = load_cuda_dlls(model_root)

        import onnxruntime as ort
        from omegaconf import flag_override
        from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

        if CUDA_PROVIDER not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime CUDA sağlayıcısı bulunamadı.")
        use_trt = os.environ.get("SSG_RAPID_TRT", "0").strip().lower() in ("1", "true", "yes")
        trt_cache = (model_root / "trt-cache") if use_trt else None
        self.detection, self.recognition = (
            _cuda_session(ort, path, (options or {}).get(path.name), trt_cache=trt_cache) for path in models
        )
        if not self.recognition.get_modelmeta().custom_metadata_map.get("character"):
            raise RuntimeError("Yerel RapidOCR tanıma sözlüğü bulunamadı.")

        self.reader = RapidOCR(params={
            "Global.use_cls": False,
            "Global.text_score": 0.0,
            "Global.max_side_len": 4000,
            "Global.return_word_box": True,
            "Global.return_single_char_box": True,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.model_type": ModelType.MOBILE,
            "Det.lang_type": LangDet.CH,
            "Det.limit_side_len": 64,
            "Det.mean": [0.485, 0.456, 0.406],
            "Det.std": [0.229, 0.224, 0.225],
            "Det.box_thresh": 0.6,
            "Det.unclip_ratio": 1.5,
            "Det.use_dilation": False,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.lang_type": LangRec.LATIN,
            "Rec.rec_batch_num": 32,
        })
        # RapidOCR accepts ready ORT sessions. OmegaConf needs object values enabled
        # for these two entries so the reader uses the checked sessions directly.
        with flag_override(self.reader.cfg, "allow_objects", True):
            self.reader.cfg.Det.session = self.detection
            self.reader.cfg.Rec.session = self.recognition

    def __call__(self, image):
        result = self.reader(image)
        fields = (result.txts, result.scores, result.boxes)
        texts, scores, polygons = (value if value is not None else () for value in fields)
        if not len(texts) == len(scores) == len(polygons):
            raise ValueError("RapidOCR çıktı alanları aynı uzunlukta değil.")
        if not len(texts):
            # RapidOCR's empty result can carry a placeholder in word_results.
            return ({"rec_texts": (), "rec_scores": (), "rec_polys": ()},)
        # The Latin model sometimes reads uppercase I as lowercase l in this label.
        texts = tuple(API_LABEL_CONFUSION.sub("API", text) for text in texts)
        words = tuple(line or () for line in (getattr(result, "word_results", None) or ()))
        return ({"rec_texts": texts, "rec_scores": scores, "rec_polys": polygons,
                 "text_word": [[word for word, _, _ in line] for line in words],
                 "text_word_region": [[box for _, _, box in line] for line in words]},)
