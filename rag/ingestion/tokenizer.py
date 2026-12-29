"""Split text into words for the BM25 keyword search.

Ingestion and retrieval must both use this function. Otherwise the words of a
question would not match the words in the index.
"""

import unicodedata

from rag.ingestion.garbled import INVISIBLE_JOINERS

# Unicode categories that start with these letters are part of a word: letters,
# marks (vowel signs and accents) and numbers.
WORD_CATEGORIES = ("L", "M", "N")


def tokenize_for_bm25(text: str) -> list[str]:
    """Split text into lowercase words. Tamil and Hindi words stay whole."""
    # The invisible characters go first: one of them between the two halves of
    # a vowel sign would stop NFC from joining the halves.
    text = text.translate(INVISIBLE_JOINERS).lower()
    text = unicodedata.normalize("NFC", text)
    spaced = "".join(
        character if is_word_character(character) else " " for character in text
    )
    return spaced.split()


def is_word_character(character: str) -> bool:
    """Tell whether a character is a letter, a vowel sign, an accent or a number."""
    return unicodedata.category(character)[0] in WORD_CATEGORIES
