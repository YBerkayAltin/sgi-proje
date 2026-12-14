"""Download a pinned, small external evaluation pool. Normal OCR never runs this module."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from random import Random
import re
from urllib.parse import quote
from urllib.request import Request, urlopen

from sensitive_rules import Category, Status


SEED = 1101
ROOT = Path(".stage11-data")
SCREEN_ANNOTATIONS = Path("screenleak/image/corpus/sample/annotations_sample.jsonl")
SOURCES = {
    "screenleak": ("https://github.com/screenpipe/screenleak", "3670788846e99a64ae93128c0fa97f180f5825f6", "CC-BY-4.0"),
    "turkish-pii": ("https://huggingface.co/datasets/fevziegeyurtsevenler/turkish-pii-corpus", "2e770a8321133c6cc135f6cb3f8cd2212ea76604", "Apache-2.0"),
    "turkish-ocr": ("https://huggingface.co/datasets/moganai/TurkishOCR-Bench", "21ddad539033040d797fa3954601209a2e43eecc", "CC BY (selected pages)"),
}
TEXT_LABELS = {"TCKN": Category.TCKN, "IBAN": Category.IBAN, "PHONE": Category.PHONE,
               "EMAIL": Category.EMAIL, "CREDIT_CARD": Category.CARD}
TOKEN_PREFIX = re.compile(r"^(?:sk-|gh[pousr]_|AKIA|xox[baprs]-|AIza|glpat-|tok_)")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def get_file(root, source, filename):
    relative = PurePosixPath(filename)
    if relative.is_absolute() or ".." in relative.parts or "\\" in filename:
        raise ValueError("Veri dosyası yolu geçersiz.")
    path = root / source / relative
    if path.is_file() and path.stat().st_size:
        return path
    base, revision, _ = SOURCES[source]
    if source == "screenleak":
        base = base.replace("github.com", "raw.githubusercontent.com")
        url = f"{base}/{revision}/{quote(filename)}"
    else:
        url = f"{base}/resolve/{revision}/{quote(filename)}"
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "SensitiveScreenGuard/11"}), timeout=18) as response:
                payload = response.read(20 * 1024**2 + 1)
            break
        except OSError:
            if attempt == 2:
                raise
    if not payload or len(payload) > 20 * 1024**2:
        raise ValueError(f"Örnek dosyası boyutu geçersiz: {filename}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return path


def choose_documents(rows):
    rng = Random(SEED)
    chosen = []
    documents = set()
    for category in ("akademik", "tablo"):
        eligible = [row for row in rows if row["lisans"] == "by" and row["kategori"] == category]
        for row in rng.sample(eligible, len(eligible)):
            if row["belge"] not in documents:
                chosen.append(row)
                documents.add(row["belge"])
            if sum(item["kategori"] == category for item in chosen) == 5:
                break
    return chosen


def download(root):
    annotation = get_file(root, "screenleak", "image/corpus/sample/annotations_sample.jsonl")
    screens = read_rows(annotation)
    text = get_file(root, "turkish-pii", "pii_corpus.jsonl")
    documents = choose_documents(read_rows(get_file(root, "turkish-ocr", "metadata.jsonl")))
    entries = (("screenleak", "image/" + row["image_path"]) for row in screens)
    pages = (("turkish-ocr", row[key]) for row in documents for key in ("file_name", "dogru_metin_dosya"))
    with ThreadPoolExecutor(max_workers=5) as pool:
        files = list(pool.map(lambda item: get_file(root, *item), (*entries, *pages)))
    manifest = {"seed": SEED, "sources": {name: dict(zip(("url", "revision", "license"), values, strict=True))
                                          for name, values in SOURCES.items()},
                "screens": {"split": "public sample", "annotation": "original pixel xywh",
                            "ids": [row["id"] for row in screens],
                            "mapping": {"private_email": "E-POSTA", "secret (token prefix)": "API ANAHTARI"}},
                "text": {"split": "train (external evaluation only)", "annotation": "character start/end",
                         "ids": list(range(1, len(read_rows(text)) + 1)), "mapping": TEXT_LABELS},
                "documents": [{"id": row["id"], "document": row["belge"], "split": "test", "license": row["lisans"],
                               "source": row["url"], "image": row["file_name"], "reference": row["dogru_metin_dosya"]}
                              for row in documents],
                "files": {file.relative_to(root).as_posix(): {"bytes": file.stat().st_size,
                                                              "sha256": sha256(file.read_bytes()).hexdigest()}
                          for file in (annotation, text, root / "turkish-ocr/metadata.jsonl", *files)}}
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def screen_scenes(root):
    from PIL import Image
    from robustness import Gold, Scene
    from masking import require_box

    base = root / "screenleak/image"
    for row in read_rows(root / SCREEN_ANNOTATIONS):
        size = row["width_px"], row["height_px"]
        scene = Scene(row["id"], size, theme=row["theme"] if row["theme"] in ("light", "dark") else "light")
        with Image.open(base / row["image_path"]) as image:
            if image.size != size:
                raise ValueError(f"Görüntü boyutu uyuşmuyor: {scene.name}")
            scene.image = image.convert("RGB")
        scene.annotated_boxes = tuple(require_box(tuple(span["bbox"]), size) for span in row["spans"])
        for span, box in zip(row["spans"], scene.annotated_boxes, strict=True):
            category, status = Category.EMAIL, Status.CANDIDATE
            if span["label"] != "private_email":
                if span["label"] != "secret" or not TOKEN_PREFIX.match(span["text"]):
                    continue
                category, status = Category.API_KEY, Status.SUSPECTED
            scene.gold.append(Gold(category, span["text"].strip("<>"), status, (box,)))
        yield scene


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    download(parser.parse_args().root)
