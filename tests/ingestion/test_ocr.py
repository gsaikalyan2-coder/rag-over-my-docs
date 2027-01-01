"""Offline tests for OCR, its saved results and the quality filter.

Tesseract is always replaced by a fake. All texts are invented.
"""

import logging
from pathlib import Path

import pytesseract
import pytest

from rag import config
from rag.ingestion import garbled, loaders, ocr
from rag.ingestion.loaders import DocumentPart, load_document

SCAN = config.SAMPLE_DOCS_DIR / "scanned_notice.pdf"  # three pages without text
KETTLE = config.SAMPLE_DOCS_DIR / "kettle_manual.pdf"  # three clean pages

CLEAN_TAMIL = "பூங்கா காலை ஆறு மணிக்குத் திறக்கப்படும். " * 5
BROKEN_TAMIL = CLEAN_TAMIL + " ாபூங் ோகா \ufffd"
OLD_FONT_TEXT = "cxhps dk njoktk lqcg [kqyrk gS " * 5


class FakeTesseract:
    """Stands in for pytesseract.image_to_data and counts its calls."""

    def __init__(self) -> None:
        self.text = "The invented park opens at six"
        self.confidence = 90
        self.error: Exception | None = None
        self.calls = 0

    def __call__(self, image: object, **options: object) -> dict[str, list]:
        self.calls += 1
        if self.error:
            raise self.error
        words = self.text.split()
        same = [1] * len(words)
        return {
            "text": words,
            "conf": [self.confidence] * len(words),
            "block_num": same,
            "par_num": same,
            "line_num": same,
        }


@pytest.fixture
def tesseract(monkeypatch: pytest.MonkeyPatch) -> FakeTesseract:
    fake = FakeTesseract()
    monkeypatch.setattr(pytesseract, "image_to_data", fake)
    return fake


def use_page_text(monkeypatch: pytest.MonkeyPatch, text: str, share: float = 0) -> None:
    """Make every PDF page return this text and this share of old-font text."""
    monkeypatch.setattr(loaders, "read_full_page_text", lambda page: text.strip())
    monkeypatch.setattr(loaders, "get_old_font_share", lambda page: share)


# --- Garbled text ------------------------------------------------------------
@pytest.mark.parametrize(
    "text, expected",
    [
        (CLEAN_TAMIL, False),
        (BROKEN_TAMIL, True),
        ("बगीचा सुबह छह बजे खुलता है। " * 5, False),
        ("बगीचा सुबह छह बजे खुलता है। " * 5 + "ि दखाया कीी", True),
        ("बगीचा सुबह छह बजे खुलता है। " * 5 + "।ि", True),  # sign after "।"
        ("बगीचा सुबह छह बजे खुलता है। " * 5 + "५ि", True),  # sign after a digit
        ("फ़ोन हाँ नहीं हिन्दी " * 10, False),  # correct signs after other signs
        ("க\u0bc6\u0bbeடி " * 30, False),  # a correct sign stored in two halves
        ("Plain English text \ufffd " * 20, False),
        ("ாக ாக", False),  # too few letters to judge
    ],
)
def test_garbled_text(text: str, expected: bool) -> None:
    assert garbled.is_garbled(text, old_font_share=0) is expected


@pytest.mark.parametrize("extra", ["५", "௫", "।"])  # Hindi and Tamil digit, danda
def test_digits_and_punctuation_do_not_change_the_result(extra: str) -> None:
    for text, expected in ((BROKEN_TAMIL, True), (CLEAN_TAMIL, False)):
        assert garbled.is_garbled(text + f" {extra}" * 2000, 0) is expected
        assert garbled.get_broken_share(text + extra * 2000) == garbled.get_broken_share(text)
    assert not garbled.is_garbled(extra * 60 + "\ufffd", 0)  # no letters to judge


def test_vowel_signs_still_count() -> None:
    assert garbled.count_indic_letters("கா कि ५ ௫ । a") == 4


def test_old_font_share_decides_from_the_limit_on() -> None:
    assert garbled.is_garbled(OLD_FONT_TEXT, config.LEGACY_FONT_MIN_SHARE)
    assert not garbled.is_garbled(OLD_FONT_TEXT, config.LEGACY_FONT_MIN_SHARE - 0.01)


def test_old_font_share_is_counted_by_text_length() -> None:
    class FakePage:
        def get_text(self, kind: str, flags: int) -> dict:
            old = {"text": "abc", "font": "Walkman-Chanakya905Bold"}
            also_old = {"text": "abc", "font": "Kruti Dev 010"}
            normal = {"text": "abcdef", "font": "Arial"}
            return {"blocks": [{"lines": [{"spans": [old, also_old, normal]}]}]}

    assert garbled.get_old_font_share(FakePage()) == 0.5


# --- Text and score ----------------------------------------------------------
def test_words_become_lines_and_longer_words_count_more() -> None:
    result = ocr.build_result(
        {
            "text": ["", "Hello", "you", "there", "Bye"],
            "conf": [-1, 90, 50, 90, "50"],
            "block_num": [1, 1, 1, 1, 2],
            "par_num": [0, 1, 1, 1, 1],
            "line_num": [0, 1, 1, 2, 1],
        }
    )
    assert result.text == "Hello you\nthere\n\nBye"
    assert result.score == pytest.approx((5 * 90 + 3 * 50 + 5 * 90 + 3 * 50) / 16)


# --- Pages with little or no text --------------------------------------------
def test_scanned_pages_use_the_ocr_text(tesseract: FakeTesseract) -> None:
    document = load_document(SCAN)
    assert [(part.page, part.kind) for part in document.parts] == [
        (1, "ocr"),
        (2, "ocr"),
        (3, "ocr"),
    ]
    assert document.parts[0].text == tesseract.text
    assert document.ocr_pages == (1, 2, 3)
    assert document.skipped_pages == ()


def test_low_score_is_skipped_and_logged(
    tesseract: FakeTesseract, caplog: pytest.LogCaptureFixture
) -> None:
    tesseract.confidence = config.OCR_MIN_CONFIDENCE - 1
    document = load_document(SCAN)
    assert document.parts == ()
    assert document.skipped_pages == (1, 2, 3)
    assert document.timed_out_pages == ()
    assert "scanned_notice.pdf, page 2" in caplog.text
    assert tesseract.text not in caplog.text


def test_score_at_the_limit_is_accepted(tesseract: FakeTesseract) -> None:
    tesseract.confidence = config.OCR_MIN_CONFIDENCE
    assert load_document(SCAN).ocr_pages == (1, 2, 3)


def test_page_without_any_words_is_skipped(tesseract: FakeTesseract) -> None:
    tesseract.text = ""
    document = load_document(SCAN)
    assert (document.parts, document.skipped_pages) == ((), (1, 2, 3))


def test_rejected_ocr_keeps_the_little_original_text(
    tesseract: FakeTesseract, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_page_text(monkeypatch, "Figure 4")
    tesseract.confidence = 10
    assert load_document(SCAN).parts[0] == DocumentPart("Figure 4", "text", page=1)


def test_clean_pages_never_use_ocr(tesseract: FakeTesseract) -> None:
    assert load_document(KETTLE).ocr_pages == ()
    assert tesseract.calls == 0


def test_page_with_only_a_table_is_not_sent_to_ocr(
    tesseract: FakeTesseract, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The full text is long enough, although nothing is left beside the table.
    monkeypatch.setattr(loaders, "find_page_tables", lambda page: (["| a |"], []))
    monkeypatch.setattr(loaders, "read_text_outside", lambda page, boxes: "")
    assert {part.kind for part in load_document(KETTLE).parts} == {"table"}
    assert tesseract.calls == 0


# --- Garbled pages -----------------------------------------------------------
def test_garbled_page_uses_ocr_and_skips_table_detection(
    tesseract: FakeTesseract, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(page: object) -> None:
        pytest.fail("Table detection ran on an OCR page")

    monkeypatch.setattr(loaders, "find_page_tables", fail)
    use_page_text(monkeypatch, BROKEN_TAMIL)
    tesseract.text = CLEAN_TAMIL
    document = load_document(KETTLE)
    assert {part.kind for part in document.parts} == {"ocr"}
    assert document.parts[0].text == CLEAN_TAMIL.strip()


@pytest.mark.parametrize(
    "ocr_text, confidence",
    [
        (CLEAN_TAMIL, 20),  # low score
        ("பூங்கா", 95),  # much shorter
        (CLEAN_TAMIL + " ாக" * 20, 95),  # more broken letters
    ],
)
def test_worse_ocr_keeps_the_garbled_original(
    tesseract: FakeTesseract,
    monkeypatch: pytest.MonkeyPatch,
    ocr_text: str,
    confidence: int,
) -> None:
    use_page_text(monkeypatch, BROKEN_TAMIL)
    tesseract.text, tesseract.confidence = ocr_text, confidence
    document = load_document(KETTLE)
    assert document.parts[0] == DocumentPart(BROKEN_TAMIL.strip(), "text", page=1)
    assert document.skipped_pages == (1, 2, 3)


def test_old_font_page_accepts_ocr_with_a_few_broken_letters(
    tesseract: FakeTesseract, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_page_text(monkeypatch, OLD_FONT_TEXT, share=0.9)
    tesseract.text = "बगीचा सुबह छह बजे खुलता है। " * 6 + "कीी"
    assert load_document(KETTLE).ocr_pages == (1, 2, 3)


def test_rejected_old_font_page_is_marked_as_hindi(
    tesseract: FakeTesseract, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_page_text(monkeypatch, OLD_FONT_TEXT, share=0.9)
    tesseract.confidence = 10
    part = load_document(KETTLE).parts[0]
    assert (part.kind, part.lang) == ("text", "hi")


# --- Saved results -----------------------------------------------------------
def test_second_run_uses_the_saved_results(tesseract: FakeTesseract) -> None:
    first = load_document(SCAN)
    assert tesseract.calls == 3
    assert load_document(SCAN) == first
    assert tesseract.calls == 3


def test_changing_the_filter_does_not_repeat_ocr(
    tesseract: FakeTesseract, monkeypatch: pytest.MonkeyPatch
) -> None:
    tesseract.confidence = 60
    assert load_document(SCAN).skipped_pages == (1, 2, 3)
    monkeypatch.setattr(config, "OCR_MIN_CONFIDENCE", 50)
    assert load_document(SCAN).ocr_pages == (1, 2, 3)
    assert tesseract.calls == 3


def test_changing_the_ocr_settings_repeats_ocr(
    tesseract: FakeTesseract, monkeypatch: pytest.MonkeyPatch
) -> None:
    load_document(SCAN)
    monkeypatch.setattr(config, "OCR_DPI", 150)
    load_document(SCAN)
    assert tesseract.calls == 6


def test_every_page_is_saved_before_the_next_one(
    tesseract: FakeTesseract, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_run = ocr.run_tesseract

    def stop_at_page_3(page: object) -> ocr.OcrResult:
        if page.number == 2:
            raise KeyboardInterrupt
        return real_run(page)

    monkeypatch.setattr(ocr, "run_tesseract", stop_at_page_3)
    with pytest.raises(KeyboardInterrupt):
        load_document(SCAN)
    monkeypatch.setattr(ocr, "run_tesseract", real_run)
    assert load_document(SCAN).ocr_pages == (1, 2, 3)
    assert tesseract.calls == 3


def test_half_written_line_costs_only_that_page(tesseract: FakeTesseract) -> None:
    load_document(SCAN)
    path = ocr.get_cache_path(ocr.hash_file(SCAN))
    content = path.read_text(encoding="utf-8").rstrip()
    path.write_text(content[:-20], encoding="utf-8")
    load_document(SCAN)
    assert tesseract.calls == 4
    load_document(SCAN)
    assert tesseract.calls == 4


def test_invisible_tamil_characters_are_removed(tesseract: FakeTesseract) -> None:
    tesseract.text = "பூங்கா\u200c திறக்கும்\u200c"
    assert load_document(SCAN).parts[0].text == "பூங்கா திறக்கும்"


def test_unreadable_saved_results_are_logged_and_ocr_runs(
    tesseract: FakeTesseract, caplog: pytest.LogCaptureFixture
) -> None:
    # A folder in place of the file makes both reading and saving fail.
    ocr.get_cache_path(ocr.hash_file(SCAN)).mkdir(parents=True)
    document = load_document(SCAN)
    assert document.ocr_pages == (1, 2, 3)
    assert document.parts[0].text == tesseract.text
    assert tesseract.calls == 3
    assert "Cannot read saved OCR, page 1" in caplog.text


def test_unsaved_result_is_logged_and_still_used(
    tesseract: FakeTesseract, caplog: pytest.LogCaptureFixture
) -> None:
    config.OCR_CACHE_DIR.write_text("a file where the folder should be")
    document = load_document(SCAN)
    assert document.ocr_pages == (1, 2, 3)
    assert document.parts[0].text == tesseract.text
    assert "Cannot save OCR result, page 1" in caplog.text


# --- Failures ----------------------------------------------------------------
def test_timeout_is_skipped_listed_and_never_saved(tesseract: FakeTesseract) -> None:
    tesseract.error = RuntimeError("Tesseract process timeout")
    document = load_document(SCAN)
    assert document.parts == ()
    assert document.skipped_pages == document.timed_out_pages == (1, 2, 3)
    assert not ocr.get_cache_path(ocr.hash_file(SCAN)).exists()

    tesseract.error = None
    assert load_document(SCAN).ocr_pages == (1, 2, 3)


def test_timeout_keeps_the_garbled_original(
    tesseract: FakeTesseract, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_page_text(monkeypatch, BROKEN_TAMIL)
    tesseract.error = RuntimeError("Tesseract process timeout")
    assert load_document(KETTLE).parts[0].text == BROKEN_TAMIL.strip()


def test_other_ocr_error_is_skipped_but_is_not_a_timeout(
    tesseract: FakeTesseract, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    tesseract.error = pytesseract.TesseractError(1, "timeout setting is wrong")
    document = load_document(SCAN)
    assert document.skipped_pages == (1, 2, 3)
    assert document.timed_out_pages == ()
    assert not ocr.get_cache_path(ocr.hash_file(SCAN)).exists()


def test_missing_tesseract_is_a_setup_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "find_tesseract", lambda: None)
    with pytest.raises(ocr.TesseractMissingError, match="not installed"):
        ocr.check_tesseract()


def test_missing_language_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "find_tesseract", lambda: "tesseract")
    monkeypatch.setattr(pytesseract, "get_languages", lambda: ["eng", "hin", "osd"])
    with pytest.raises(ocr.TesseractMissingError, match="missing: tam"):
        ocr.check_tesseract()
    monkeypatch.setattr(pytesseract, "get_languages", lambda: ["eng", "hin", "tam"])
    ocr.check_tesseract()
