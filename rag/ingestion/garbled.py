"""Find pages whose extracted text is garbled.

Two kinds are known: Tamil or Hindi text with broken letters, and old Hindi
fonts whose text comes out as Latin nonsense.
"""

import unicodedata

import pymupdf

from rag import config

REPLACEMENT_CHARACTER = "\ufffd"  # stands for a letter that could not be read
# Invisible characters that only change how neighbouring letters are drawn.
INVISIBLE_JOINERS = str.maketrans("", "", "\u200c\u200d")


def is_garbled(text: str, old_font_share: float) -> bool:
    """Tell whether the full text of a page is garbled."""
    if old_font_share >= config.LEGACY_FONT_MIN_SHARE:
        return True
    if count_indic_letters(text) < config.GARBLED_MIN_INDIC_CHARS:
        return False
    return get_broken_share(text) >= config.GARBLED_MIN_BROKEN_RATE


def get_broken_share(text: str) -> float:
    """Return broken letters divided by Tamil and Hindi letters, 0 without any.

    Broken means: an unreadable letter, a sign that does not follow a letter or
    another sign, or two vowel signs in a row. Correct Tamil and Hindi have none of these.
    """
    letters = count_indic_letters(text)
    if letters == 0:
        return 0.0
    # NFC joins vowel signs that are correctly stored in two halves.
    text = unicodedata.normalize("NFC", text.translate(INVISIBLE_JOINERS))
    broken = 0
    previous = " "
    for character in text:
        if character == REPLACEMENT_CHARACTER:
            broken += 1
        elif is_sign(character) and not is_letter_or_sign(previous):
            broken += 1
        elif is_vowel_sign(character) and is_vowel_sign(previous):
            broken += 1
        previous = character
    return broken / letters


def get_old_font_share(page: pymupdf.Page) -> float:
    """Return the share of the page's text that uses an old Hindi font."""
    total = 0
    in_old_font = 0
    content = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    for block in content["blocks"]:
        for line in block["lines"]:
            for span in line["spans"]:
                length = len(span["text"].strip())
                total += length
                if is_old_font(span["font"]):
                    in_old_font += length
    return in_old_font / total if total else 0.0


def is_old_font(font_name: str) -> bool:
    """Tell whether a font such as "Kruti Dev 010" is a known old Hindi font."""
    letters = "".join(c for c in font_name.lower() if c.isalpha())
    return any(name in letters for name in config.LEGACY_FONT_NAMES)


def count_indic_letters(text: str) -> int:
    """Count the Tamil and Hindi letters and signs, without digits and punctuation."""
    return sum(is_letter_or_sign(character) for character in text)


def is_indic(character: str) -> bool:
    """Tell whether a character is in the Hindi or the Tamil Unicode block."""
    return "\u0900" <= character <= "\u097f" or "\u0b80" <= character <= "\u0bff"


def is_letter_or_sign(character: str) -> bool:
    """Tell whether this is a Hindi or Tamil letter or sign, not a digit or "।"."""
    return is_indic(character) and unicodedata.category(character)[0] in "LM"


def is_sign(character: str) -> bool:
    """Tell whether a character is a sign that must follow a letter."""
    return is_indic(character) and unicodedata.category(character) in ("Mc", "Mn")


def is_vowel_sign(character: str) -> bool:
    """Tell whether a character is a Hindi or Tamil vowel sign."""
    return "\u093e" <= character <= "\u094c" or "\u0bbe" <= character <= "\u0bcc"
