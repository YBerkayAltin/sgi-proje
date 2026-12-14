from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import fmean

from change_detection import Rectangle
from ocr import OcrResult, OcrText
from sensitive import analyze_sensitive, intersection_area
from sensitive_rules import Category, Status


@dataclass(frozen=True)
class Expected:
    category: Category
    value: str = field(repr=False)
    bounds: Rectangle


@dataclass(frozen=True)
class Example:
    ocr: OcrResult
    frame_size: tuple[int, int]
    expected: tuple[Expected, ...] = ()


@dataclass
class Scores:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        return 2 * self.tp / (2 * self.tp + self.fp + self.fn) if self.tp + self.fp + self.fn else 0.0


def iou(first: Rectangle, second: Rectangle) -> float:
    common = intersection_area(first, second)
    union = first[2] * first[3] + second[2] * second[3] - common
    return common / union if union > 0 else 0.0


def evaluate(examples: Sequence[Example]) -> dict[Category, Scores]:
    report = {category: Scores() for category in Category}
    for frame_id, example in enumerate(examples, start=1):
        result = analyze_sensitive(frame_id, example.ocr, example.frame_size)
        positives = [hit for hit in result.findings if hit.status != Status.INVALID]
        pairs = []
        for hit_id, hit in enumerate(positives):
            for expected_id, target in enumerate(example.expected):
                if hit.category != target.category or hit.value != target.value:
                    continue
                overlap = iou(hit.source_bounds, target.bounds)
                if overlap >= 0.5:
                    pairs.append((overlap, hit_id, expected_id))

        hits, expected = set(), set()
        for _, hit_id, expected_id in sorted(pairs, reverse=True):
            if hit_id not in hits and expected_id not in expected:
                hits.add(hit_id)
                expected.add(expected_id)
                report[positives[hit_id].category].tp += 1
        for hit_id, hit in enumerate(positives):
            report[hit.category].fp += hit_id not in hits
        for expected_id, target in enumerate(example.expected):
            report[target.category].fn += expected_id not in expected
    return report


DEFAULT_BOX = (20, 20, 500, 20)
TCKN_SAMPLE = "12345678950"  # Generated from the fixed synthetic digits 123456789.
CARD_SAMPLE = "4242424242424242"  # Stripe's public test card.
IBAN_SAMPLE = "TR12000000A12B3456CDE78901"  # Generated with a dummy provider code and account.
PHONE_SAMPLE = "+905000000031"
EMAIL_SAMPLE = "demo.user+trial@sample-domain.invalid"
PASSWORD_SAMPLE = "DemoPass-Stage3!"
GITHUB_SAMPLE = "ghp_" + "FAKE" * 9
API_SAMPLE = "Synthetic-Demo-Token-42"


def block(text: str, bounds: Rectangle = DEFAULT_BOX, confidence: float = 0.95) -> OcrText:
    x, y, w, h = bounds
    return OcrText(text, confidence, ((x, y), (x + w - 1, y), (x + w - 1, y + h - 1), (x, y + h - 1)), bounds)


def synthetic_examples() -> tuple[Example, ...]:
    size = (800, 600)

    def sample(text: str, category: Category | None = None, value: str = "") -> Example:
        expected = () if category is None else (Expected(category, value, DEFAULT_BOX),)
        return Example(OcrResult((block(text),)), size, expected)

    return (
        sample(f"Kimlik no: {TCKN_SAMPLE}", Category.TCKN, TCKN_SAMPLE),
        sample("Formdaki T.C. Kimlik No: 123 456 789 50", Category.TCKN, TCKN_SAMPLE),
        sample("TCKN: 1234567895O", Category.TCKN, TCKN_SAMPLE),  # OCR replaced the last zero.
        sample("TCKN: 02345678950"),
        sample("Ref: 12345678950"),
        sample(f"Odeme karti: {CARD_SAMPLE}", Category.CARD, CARD_SAMPLE),
        sample("Kart: 4242-4242-4242-4242", Category.CARD, CARD_SAMPLE),
        sample("Card: 4242424242424243"),
        sample("Order ID: 4242424242424242"),
        sample(CARD_SAMPLE),  # In this negative example the same digits are an unlabelled serial.
        sample(f"Havale IBAN: {IBAN_SAMPLE}", Category.IBAN, IBAN_SAMPLE),
        sample("IBAN: TR12 0000 00A1 2B34 56CD E789 01", Category.IBAN, IBAN_SAMPLE),
        sample("IBAN: TR12 0000 00A1 2B34"),
        sample("IBAN: TR13000000A12B3456CDE78901"),
        Example(OcrResult((block("IBAN: TR12 0000", (20, 20, 260, 20)),
                           block("00A1 2B34 56CD E789 01", (32, 43, 250, 20)))), size,
                (Expected(Category.IBAN, IBAN_SAMPLE, (20, 20, 262, 43)),)),
        Example(OcrResult((block("IBAN: TR12 0000", (20, 20, 260, 20)),
                           block("00A1 2B34", (32, 43, 120, 20)), block("56CD E789 01", (32, 66, 145, 20)))),
                size, (Expected(Category.IBAN, IBAN_SAMPLE, (20, 20, 260, 66)),)),
        sample(f"Iletisim adresi {EMAIL_SAMPLE}.", Category.EMAIL, EMAIL_SAMPLE),
        sample("demo.user+trial @ sample-domain . invalid", Category.EMAIL, EMAIL_SAMPLE),
        sample("demo.user+trial sample-domain.invalid", Category.EMAIL, EMAIL_SAMPLE),  # OCR missed @.
        sample("demo..user@example.invalid"),
        sample("https://example.invalid/profile"),
        sample("Arayin +90 (500) 000-00-31", Category.PHONE, PHONE_SAMPLE),
        sample("Cep: 0500 000 00 31", Category.PHONE, PHONE_SAMPLE),
        sample("5000000031", Category.PHONE, PHONE_SAMPLE),
        sample("Telefon: 0500 000 00 3"),
        sample("SKU: 5000000031"),
        sample("5000000031"),  # In this negative example the digits are an unlabelled product code.
        sample(f"Parola: {PASSWORD_SAMPLE}", Category.PASSWORD, PASSWORD_SAMPLE),
        sample('Password = "stage three sample!"', Category.PASSWORD, "stage three sample!"),
        sample(PASSWORD_SAMPLE, Category.PASSWORD, PASSWORD_SAMPLE),  # No label in the OCR output.
        sample("passwd: ********", Category.PASSWORD, "********"),
        sample("The password policy was updated."),
        sample(f"Test token {GITHUB_SAMPLE}", Category.API_KEY, GITHUB_SAMPLE),
        sample(f"Authorization: Bearer {API_SAMPLE}", Category.API_KEY, API_SAMPLE),
        sample(f"API_KEY = {API_SAMPLE}", Category.API_KEY, API_SAMPLE),
        sample(API_SAMPLE, Category.API_KEY, API_SAMPLE),  # No label or known prefix.
        sample("secret_key: your_api_key"),
        sample("API token documentation was updated."),
    )


if __name__ == "__main__":
    examples = synthetic_examples()
    print(f"{len(examples)} sentetik OCR karesi")
    print(f"{'Kategori':<14} {'TP':>4} {'FP':>4} {'FN':>4} {'Precision':>9} {'Recall':>7} {'F1':>7}")
    for category, scores in evaluate(examples).items():
        print(f"{category:<14} {scores.tp:>4} {scores.fp:>4} {scores.fn:>4} "
              f"{scores.precision:>9.3f} {scores.recall:>7.3f} {scores.f1:>7.3f}")
    elapsed = fmean(analyze_sensitive(index, example.ocr, example.frame_size).elapsed_ms
                    for _ in range(100) for index, example in enumerate(examples))
    print(f"Tespit ortalamasi {elapsed:.3f} ms/kare (100 tekrar, OCR suresi haric)")
