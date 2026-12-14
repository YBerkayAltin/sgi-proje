import pytest

from ocr import OcrResult
from sensitive_eval import EMAIL_SAMPLE, Example, Expected, Scores, block, evaluate, synthetic_examples
from sensitive_rules import Category


def test_evaluation_matches_value_category_and_location_once_each():
    expected = Expected(Category.EMAIL, EMAIL_SAMPLE, (10, 15, 180, 20))
    shifted = Expected(Category.EMAIL, EMAIL_SAMPLE, (420, 100, 180, 20))
    wrong_value = Expected(Category.EMAIL, "other@example.invalid", expected.bounds)
    hits = (block(EMAIL_SAMPLE, expected.bounds), block(EMAIL_SAMPLE, (10, 60, 180, 20)))

    report = evaluate([Example(OcrResult(hits), (800, 400), (expected, shifted, wrong_value))])

    scores = report[Category.EMAIL]
    assert scores == Scores(tp=1, fp=1, fn=2)
    assert scores.precision == 0.5
    assert scores.recall == pytest.approx(1 / 3)
    assert scores.f1 == 0.4


def test_evaluation_includes_all_categories_with_zero_for_missing_denominators():
    report = evaluate([])
    assert set(report) == set(Category)
    assert all(item.precision == item.recall == item.f1 == 0 for item in report.values())


def test_synthetic_benchmark_counts_known_ambiguity_cases():
    report = evaluate(synthetic_examples())
    assert report[Category.CARD] == Scores(tp=2, fp=1, fn=0)
    assert report[Category.PHONE] == Scores(tp=3, fp=1, fn=0)
    assert report[Category.IBAN] == Scores(tp=4, fp=0, fn=0)
