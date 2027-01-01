"""Offline tests for the BM25 tokenizer. All texts are invented."""

import unicodedata

import pytest

from rag.ingestion.tokenizer import tokenize_for_bm25


@pytest.mark.parametrize(
    "text, words",
    [
        ("The Park opens at 6!", ["the", "park", "opens", "at", "6"]),
        ("பூங்கா காலை திறக்கும்.", ["பூங்கா", "காலை", "திறக்கும்"]),
        ("बगीचा सुबह खुलता है।", ["बगीचा", "सुबह", "खुलता", "है"]),
        ("Python-இல் நிரல்", ["python", "இல்", "நிரல்"]),
        ("| Tea | 10 |\n| --- | --- |", ["tea", "10"]),
        ("max_tokens, **bold**, _word_", ["max", "tokens", "bold", "word"]),
        ("", []),
        (" ... \n", []),
    ],
)
def test_text_becomes_lowercase_whole_words(text: str, words: list[str]) -> None:
    assert tokenize_for_bm25(text) == words


@pytest.mark.parametrize(
    "in_document, in_question",
    [
        ("க\u0bca", "க\u0bc6\u0bbe"),  # Tamil sign "o", whole and in two halves
        ("க\u0bca", "க\u0bc6\u200c\u0bbe"),  # and with an invisible character inside
        ("\u0958लम", "क\u093cलम"),  # Hindi letter with a dot, as one or two
        ("क्\u200dष", "क्ष"),
        ("பூங்கா\u200c", "பூங்கா"),
        ("Caf\u00e9", "cafe\u0301"),
    ],
)
def test_same_word_matches_however_it_is_stored(
    in_document: str, in_question: str
) -> None:
    assert in_document != in_question
    words = tokenize_for_bm25(in_document)
    assert len(words) == 1
    assert words == tokenize_for_bm25(in_question)


def test_words_are_in_nfc() -> None:
    text = unicodedata.normalize("NFD", "கொடி Café")
    assert tokenize_for_bm25(text) == ["கொடி", "café"]
