"""Cut the parts of a document into chunks that are small enough to search.

Every part is cut on its own, so a chunk never crosses a page or a heading.
Tables are never cut.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

from rag import config
from rag.contracts import Chunk, Language
from rag.ingestion.loaders import DocumentPart

LANGUAGES: tuple[Language, ...] = ("en", "ta", "hi")  # the first one wins a tie
DEFAULT_LANGUAGE: Language = "en"
INVISIBLE_JOINERS = "\u200c\u200d"  # they belong to the letter before them

Span = tuple[int, int]  # start and end position in a text


def chunk_document(source: str, parts: Sequence[DocumentPart]) -> list[Chunk]:
    """Cut all parts of one file into chunks, numbered from 1 in reading order.

    `source` is the file name. It becomes part of every chunk ID.
    """
    # Letters per page or section, and in the whole document. They decide the
    # language of a chunk that has no letters itself, such as a table of numbers.
    places = number_places(parts)
    place_letters: dict[int, Counter[Language]] = {}
    document_letters: Counter[Language] = Counter()
    for part, place in zip(parts, places):
        letters = count_part_letters(part)
        place_letters.setdefault(place, Counter()).update(letters)
        document_letters.update(letters)

    chunks: list[Chunk] = []
    for part, place in zip(parts, places):
        texts = [part.text] if part.kind == "table" else split_text(part.text)
        for text in texts:
            lang = part.lang or pick_language(
                count_letters(text),
                place_letters[place],
                document_letters,
            )
            chunk = Chunk(
                chunk_id=f"{source}::{len(chunks) + 1:05d}",
                text=text,
                source=source,
                page=part.page,
                section=part.section,
                lang=lang,
                kind=part.kind,
            )
            chunks.append(chunk)
    return chunks


def number_places(parts: Sequence[DocumentPart]) -> list[int]:
    """Return for every part the number of the page or section it belongs to.

    The loaders return the text of a place first, then its tables. So a text
    always starts a new place, even under the same heading as the one before.
    """
    places: list[int] = []
    place = 0
    previous: DocumentPart | None = None
    for part in parts:
        is_same_place = (
            previous is not None
            and part.kind == "table"
            and (part.page, part.section) == (previous.page, previous.section)
        )
        if not is_same_place:
            place += 1
        places.append(place)
        previous = part
    return places


# --- Cutting text ------------------------------------------------------------
def split_text(text: str) -> list[str]:
    """Cut a text between words into pieces of at most CHUNK_SIZE_CHARS.

    Each piece repeats up to CHUNK_OVERLAP_CHARS from the end of the piece before
    it, so a sentence at a cut can still be found.
    """
    words = find_words(text)
    pieces: list[str] = []
    first = 0
    while first < len(words):
        start = words[first][0]
        last = first
        while last + 1 < len(words) and fits(start, words[last + 1]):
            last += 1
        pieces.append(text[start : words[last][1]])
        if last + 1 == len(words):
            break
        first = find_next_first_word(words, first, last)
    return pieces


def find_next_first_word(words: Sequence[Span], first: int, last: int) -> int:
    """Return the word the next piece starts with, going back for the overlap.

    `first` and `last` are the first and last word of the piece just made. The
    next piece always has room for the word after `last`, so it adds new text.
    """
    next_first = last + 1
    for index in range(last, first, -1):
        start = words[index][0]
        overlap = words[last][1] - start
        if overlap > config.CHUNK_OVERLAP_CHARS or not fits(start, words[last + 1]):
            break
        next_first = index
    return next_first


def fits(start: int, word: Span) -> bool:
    """Tell whether a piece from `start` to the end of a word is short enough."""
    return word[1] - start <= config.CHUNK_SIZE_CHARS


def find_words(text: str) -> list[Span]:
    """Return the position of every word. A word over the limit is cut up."""
    words: list[Span] = []
    for match in re.finditer(r"\S+", text):
        start, end = match.span()
        while end - start > config.CHUNK_SIZE_CHARS:
            cut = find_cut_in_word(text, start)
            words.append((start, cut))
            start = cut
        words.append((start, end))
    return words


def find_cut_in_word(text: str, start: int) -> int:
    """Return where to cut a too long word, never between a letter and its sign."""
    limit = start + config.CHUNK_SIZE_CHARS
    cut = limit
    while cut > start and belongs_to_previous_letter(text[cut]):
        cut -= 1
    return cut if cut > start else limit  # only signs: damaged text, cut anywhere


def belongs_to_previous_letter(character: str) -> bool:
    """Tell whether a character is a vowel sign or another mark on a letter."""
    is_mark = unicodedata.category(character).startswith("M")
    return is_mark or character in INVISIBLE_JOINERS


# --- Language ----------------------------------------------------------------
def pick_language(*letter_counts: Counter[Language]) -> Language:
    """Return the most common language of the first count that has any letters."""
    for letters in letter_counts:
        if letters.total():
            return max(LANGUAGES, key=lambda language: letters[language])
    return DEFAULT_LANGUAGE


def count_part_letters(part: DocumentPart) -> Counter[Language]:
    """Count the letters of a part. A language set by the loader gets them all."""
    letters = count_letters(part.text)
    return Counter({part.lang: letters.total()}) if part.lang else letters


def count_letters(text: str) -> Counter[Language]:
    """Count Tamil, Hindi and other letters. Vowel signs and digits do not count."""
    letters: Counter[Language] = Counter()
    for character in text:
        if not character.isalpha():
            continue
        if "\u0b80" <= character <= "\u0bff":
            letters["ta"] += 1
        elif "\u0900" <= character <= "\u097f":
            letters["hi"] += 1
        else:
            letters["en"] += 1
    return letters
