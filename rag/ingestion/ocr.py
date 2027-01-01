"""Read page pictures with Tesseract, save every result, and check its quality.

Results are saved in `config.OCR_CACHE_DIR`, one file per document and one line
per page, before any quality check. So the checks can change without OCR
running again.
"""

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

from rag import config
from rag.ingestion.garbled import get_broken_share

logger = logging.getLogger(__name__)

# Tesseract adds this invisible character after many Tamil letters. Left in, it
# would stop words from matching the same words in a question.
ZERO_WIDTH_NON_JOINER = "\u200c"

# Called with the page number and the page count just before a page is read.
OcrProgress = Callable[[int, int], None]


class TesseractMissingError(Exception):
    """Tesseract or one of its languages is not installed."""


class OcrError(Exception):
    """One page could not be read by OCR."""


class OcrTimeoutError(OcrError):
    """OCR of one page took longer than OCR_TIMEOUT_SECONDS."""


@dataclass(frozen=True)
class OcrResult:
    """The text Tesseract read on one page, and how sure it was (0 to 100)."""

    text: str
    score: float


def check_tesseract() -> None:
    """Raise TesseractMissingError when Tesseract or a language is missing."""
    program = config.find_tesseract()
    if program is None:
        raise TesseractMissingError(
            "Tesseract is not installed. See the setup steps in README.md."
        )
    pytesseract.pytesseract.tesseract_cmd = program
    try:
        installed = pytesseract.get_languages()
    except pytesseract.TesseractNotFoundError as error:
        raise TesseractMissingError(f"Tesseract does not start: {program}") from error
    missing = [name for name in config.OCR_LANGUAGES.split("+") if name not in installed]
    if missing:
        raise TesseractMissingError(
            f"Tesseract languages are missing: {', '.join(missing)}. "
            "See the setup steps in README.md."
        )


def read_page_with_ocr(
    page: pymupdf.Page, file_hash: str, on_ocr_page: OcrProgress | None = None
) -> OcrResult:
    """Return the saved OCR result of a page, or run OCR and save the result.

    Raises OcrTimeoutError or OcrError when OCR fails; nothing is saved then.
    A result that cannot be saved is still used. `on_ocr_page` is not called for
    a saved result.
    """
    page_number = page.number + 1
    result = load_saved_result(file_hash, page_number)
    if result is None:
        if on_ocr_page:
            on_ocr_page(page_number, page.parent.page_count)
        result = run_tesseract(page)
        try:
            save_result(file_hash, page_number, result)
        except OSError as error:
            logger.warning("Cannot save OCR result, page %s: %s", page_number, error)
    return OcrResult(result.text.replace(ZERO_WIDTH_NON_JOINER, ""), result.score)


def run_tesseract(page: pymupdf.Page) -> OcrResult:
    """Draw the page as a picture and read it with Tesseract."""
    try:
        picture = page.get_pixmap(dpi=config.OCR_DPI)
        image = Image.frombytes("RGB", (picture.width, picture.height), picture.samples)
        pytesseract.pytesseract.tesseract_cmd = config.find_tesseract() or "tesseract"
        data = pytesseract.image_to_data(
            image,
            lang=config.OCR_LANGUAGES,
            timeout=config.OCR_TIMEOUT_SECONDS,
            output_type=pytesseract.Output.DICT,
        )
    except pytesseract.TesseractNotFoundError:
        raise  # a setup problem, not a problem with this page
    except Exception as error:
        # pytesseract reports a timeout as a plain RuntimeError with this text.
        if type(error) is RuntimeError and "timeout" in str(error):
            raise OcrTimeoutError(str(error)) from error
        raise OcrError(str(error)) from error
    return build_result(data)


def build_result(data: Mapping[str, Sequence]) -> OcrResult:
    """Join Tesseract's words into lines and paragraphs, and score the page.

    The score is the word confidence, where longer words count more.
    """
    text = ""
    previous_paragraph = previous_line = None
    total_length = 0
    total_confidence = 0.0
    for index, word in enumerate(data["text"]):
        confidence = float(data["conf"][index])
        if not word.strip() or confidence < 0:  # -1 marks layout, not a word
            continue
        paragraph = (data["block_num"][index], data["par_num"][index])
        line = (*paragraph, data["line_num"][index])
        if text:
            if paragraph != previous_paragraph:
                text += "\n\n"
            elif line != previous_line:
                text += "\n"
            else:
                text += " "
        text += word
        previous_paragraph, previous_line = paragraph, line
        total_length += len(word)
        total_confidence += len(word) * confidence
    score = total_confidence / total_length if total_length else 0.0
    return OcrResult(text, score)


# --- Quality checks ----------------------------------------------------------
def find_low_confidence(result: OcrResult) -> str:
    """Return why the OCR text cannot be trusted, or "" when it can."""
    if not result.text:
        return "OCR found no text"
    if result.score < config.OCR_MIN_CONFIDENCE:
        return f"OCR score {result.score:.1f} is below {config.OCR_MIN_CONFIDENCE}"
    return ""


def find_worse_text(result: OcrResult, original: str, original_broken: float) -> str:
    """Return why the OCR text is worse than the garbled original, or ""."""
    if len(result.text) < len(original) * config.OCR_MIN_LENGTH_RATIO:
        return "OCR text is much shorter than the original"
    if get_broken_share(result.text) > original_broken:
        return "OCR text has more broken letters than the original"
    return ""


# --- Saved results -----------------------------------------------------------
def hash_file(path: Path) -> str:
    """Return a fingerprint of the file's content."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def get_cache_path(file_hash: str) -> Path:
    """Return the file that holds the saved OCR results of one document."""
    return config.OCR_CACHE_DIR / f"{file_hash}.jsonl"


def get_ocr_settings() -> str:
    """Return the settings that change what Tesseract reads."""
    return f"{config.OCR_LANGUAGES}|{config.OCR_DPI}"


def save_result(file_hash: str, page_number: int, result: OcrResult) -> None:
    """Add the result of one page to the document's cache file."""
    entry = {
        "page": page_number,
        "settings": get_ocr_settings(),
        "text": result.text,
        "score": result.score,
    }
    path = get_cache_path(file_hash)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        # Starting with a new line keeps this entry apart from a line that was
        # only half written when the program was stopped.
        file.write("\n" + json.dumps(entry, ensure_ascii=False) + "\n")


def load_saved_result(file_hash: str, page_number: int) -> OcrResult | None:
    """Return the saved result of a page for the current settings, if any.

    Saved results that cannot be read count as missing.
    """
    path = get_cache_path(file_hash)
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None
    except OSError as error:
        logger.warning("Cannot read saved OCR, page %s: %s", page_number, error)
        return None
    wanted = (page_number, get_ocr_settings())
    for line in content.split("\n"):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            if (entry["page"], entry["settings"]) == wanted:
                return OcrResult(str(entry["text"]), float(entry["score"]))
        except (ValueError, KeyError, TypeError):
            logger.warning("Ignoring a damaged line in %s", path.name)
    return None
