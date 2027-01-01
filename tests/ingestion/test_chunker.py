"""Offline tests for the chunker. All texts are invented."""

import unicodedata

import pytest

from rag import config
from rag.ingestion.chunker import chunk_document, split_text
from rag.ingestion.loaders import DocumentPart, load_document

SIZE = config.CHUNK_SIZE_CHARS
OVERLAP = config.CHUNK_OVERLAP_CHARS


def numbered_words(count: int, word: str = "word") -> str:
    """Return a text in which every word is different."""
    return " ".join(f"{word}{number}" for number in range(count))


def find_overlap(before: str, after: str) -> str:
    """Return the longest end of one piece that is the start of the next."""
    for length in range(min(len(before), len(after)), 0, -1):
        if before.endswith(after[:length]):
            return after[:length]
    return ""


# --- Cutting text ------------------------------------------------------------
@pytest.mark.parametrize("length", [1, SIZE])
def test_text_up_to_the_limit_stays_whole(length: int) -> None:
    assert split_text("a" * length) == ["a" * length]


@pytest.mark.parametrize("word", ["word", "பூங்கா", "बगीचा"])
def test_long_text_is_cut_between_words_with_overlap(word: str) -> None:
    text = numbered_words(1000, word)
    all_words = text.split()
    pieces = split_text(text)
    assert len(pieces) > 2

    seen: list[str] = []
    for piece in pieces:
        assert len(piece) <= SIZE
        words = piece.split()
        first = all_words.index(words[0])  # fails when a word was cut
        assert words == all_words[first : first + len(words)]
        assert first <= len(seen)  # nothing is lost between two pieces
        seen = all_words[: first + len(words)]
    assert seen == all_words

    longest_word = max(len(word) for word in all_words)
    for before, after in zip(pieces, pieces[1:]):
        overlap = len(find_overlap(before, after))
        assert OVERLAP - longest_word - 1 <= overlap <= OVERLAP


def test_line_breaks_inside_a_piece_are_kept() -> None:
    text = "Heading\n\nFirst line\nsecond"
    assert split_text(text) == [text]


def test_overlap_is_dropped_when_the_next_word_needs_the_room() -> None:
    long_word = "x" * SIZE
    assert split_text(f"one two {long_word} end") == ["one two", long_word, "end"]


@pytest.mark.parametrize("length, is_repeated", [(OVERLAP, True), (OVERLAP + 1, False)])
def test_overlap_limit_is_exact(length: int, is_repeated: bool) -> None:
    last_word = "b" * length
    first_piece = "a" * (SIZE - length - 1) + " " + last_word
    second_piece = f"{last_word} next" if is_repeated else "next"
    assert split_text(f"{first_piece} next") == [first_piece, second_piece]


def test_too_long_word_is_cut_without_losing_text() -> None:
    word = "".join(chr(ord("a") + number % 26) for number in range(SIZE * 2 + 50))
    pieces = split_text(word)
    assert [len(piece) for piece in pieces] == [SIZE, SIZE, 50]
    assert "".join(pieces) == word


def test_overlap_never_starts_inside_a_cut_word() -> None:
    # The rest of the cut word is short enough to be repeated, but it is not the
    # start of a word.
    rest = "y" * 50
    pieces = split_text("x" * SIZE + rest + " " + "z" * SIZE)
    assert pieces == ["x" * SIZE, rest, "z" * SIZE]
    middle = "m" * (SIZE - 10)
    pieces = split_text("x" * SIZE + rest + " short " + middle)
    assert pieces == ["x" * SIZE, f"{rest} short", f"short {middle}"]


@pytest.mark.parametrize("syllable", ["கா", "கி", "की", "क\u200dी"])
@pytest.mark.parametrize("shift", [0, 1, 2])
def test_letters_keep_their_vowel_signs(syllable: str, shift: int) -> None:
    word = "a" * shift + syllable * SIZE
    pieces = split_text(word)
    assert "".join(pieces) == word
    for piece in pieces:
        assert len(piece) <= SIZE
        assert not unicodedata.category(piece[0]).startswith("M")
        assert piece[0] != "\u200d"


def test_damaged_word_of_only_vowel_signs_is_still_cut() -> None:
    word = "ி" * (SIZE + 10)
    assert [len(piece) for piece in split_text(word)] == [SIZE, 10]


# --- Chunks ------------------------------------------------------------------
def test_sample_pdf_chunks_have_ids_and_pages() -> None:
    parts = load_document(config.SAMPLE_DOCS_DIR / "kettle_manual.pdf").parts
    chunks = chunk_document("kettle_manual.pdf", parts)
    assert [(chunk.chunk_id, chunk.page, chunk.kind) for chunk in chunks] == [
        ("kettle_manual.pdf::00001", 1, "text"),
        ("kettle_manual.pdf::00002", 2, "text"),
        ("kettle_manual.pdf::00003", 2, "table"),
        ("kettle_manual.pdf::00004", 3, "text"),
    ]
    assert {chunk.source for chunk in chunks} == {"kettle_manual.pdf"}


def test_chunks_never_cross_sections() -> None:
    parts = [
        DocumentPart(numbered_words(400, "red"), "text", section="Red"),
        DocumentPart(numbered_words(400, "blue"), "ocr", section="Blue"),
    ]
    chunks = chunk_document("colours.md", parts)
    assert {(chunk.section, chunk.kind) for chunk in chunks} == {
        ("Red", "text"),
        ("Blue", "ocr"),
    }
    for chunk in chunks:
        assert ("red" in chunk.text) == (chunk.section == "Red")
        assert ("blue" in chunk.text) == (chunk.section == "Blue")
    numbers = [int(chunk.chunk_id.split("::")[1]) for chunk in chunks]
    assert numbers == list(range(1, len(chunks) + 1))


def test_tables_are_never_split() -> None:
    table = "| a | b |\n| --- | --- |\n" + "| one | two |\n" * 300
    (chunk,) = chunk_document("a.pdf", [DocumentPart(table, "table", page=1)])
    assert len(chunk.text) > SIZE
    assert chunk.text == table


def test_part_with_only_a_heading_is_kept() -> None:
    parts = [
        DocumentPart("# Rules", "text", section="Rules"),
        DocumentPart("## Fees\nTen rupees", "text", section="Fees"),
    ]
    chunks = chunk_document("rules.md", parts)
    assert [chunk.text for chunk in chunks] == ["# Rules", "## Fees\nTen rupees"]


def test_no_parts_give_no_chunks() -> None:
    assert chunk_document("empty.md", []) == []


# --- Language ----------------------------------------------------------------
@pytest.mark.parametrize(
    "text, expected",
    [
        ("The park opens at six", "en"),
        ("பூங்கா காலை திறக்கும் at 6", "ta"),
        ("बगीचा सुबह खुलता है at 6", "hi"),
        ("கா abc", "en"),
        ("12 + 30", "en"),  # no letters anywhere
    ],
)
def test_language_is_the_script_with_the_most_letters(text: str, expected: str) -> None:
    (chunk,) = chunk_document("a.txt", [DocumentPart(text, "text")])
    assert chunk.lang == expected


def test_each_chunk_has_its_own_language() -> None:
    text = numbered_words(300, "park") + " " + numbered_words(300, "பூங்கா")
    chunks = chunk_document("a.txt", [DocumentPart(text, "text")])
    assert (chunks[0].lang, chunks[-1].lang) == ("en", "ta")


def test_chunk_without_letters_uses_its_page_then_the_document() -> None:
    parts = [
        DocumentPart("बगीचा सुबह खुलता है " * 5, "text", page=1),
        DocumentPart("பூங்கா", "text", page=2),
        DocumentPart("| 1 | 2 |", "table", page=2),
        DocumentPart("| 3 | 4 |", "table", page=3),
    ]
    chunks = chunk_document("a.pdf", parts)
    assert [chunk.lang for chunk in chunks] == ["hi", "ta", "ta", "hi"]


@pytest.mark.parametrize(
    "between",
    [
        [],  # the two "Notes" sections are directly after each other
        [DocumentPart("Prices\nTen rupees", "text", section="Prices")],
    ],
)
def test_sections_with_the_same_heading_are_counted_separately(
    between: list[DocumentPart],
) -> None:
    numbers = DocumentPart("| 1 | 2 |", "table", section="Notes")
    parts = [
        DocumentPart("Notes\n" + "பூங்கா " * 3, "text", section="Notes"),
        numbers,
        *between,
        DocumentPart("Notes\n" + "बगीचा " * 50, "text", section="Notes"),
        numbers,
    ]
    chunks = chunk_document("a.docx", parts)
    assert [chunk.lang for chunk in chunks if chunk.kind == "table"] == ["ta", "hi"]


def test_language_set_by_the_loader_wins_and_counts_for_the_document() -> None:
    parts = [
        DocumentPart("cxhps dk njoktk", "text", page=1, lang="hi"),
        DocumentPart("| 1 | 2 |", "table", page=2),
    ]
    chunks = chunk_document("old_font.pdf", parts)
    assert [chunk.lang for chunk in chunks] == ["hi", "hi"]
