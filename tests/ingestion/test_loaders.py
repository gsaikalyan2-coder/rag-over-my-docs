"""Offline tests for the document loaders."""

from pathlib import Path

import docx
import pymupdf
import pytest
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from rag import config
from rag.ingestion import loaders
from rag.ingestion.loaders import DocumentPart, load_document

SAMPLES = config.SAMPLE_DOCS_DIR


@pytest.fixture(scope="module")
def kettle_parts() -> list[DocumentPart]:
    """The sample PDF, loaded once because finding tables is slow."""
    return load_parts(SAMPLES / "kettle_manual.pdf")


def load_parts(path: Path) -> list[DocumentPart]:
    return list(load_document(path).parts)


def write_file(folder: Path, name: str, content: str) -> Path:
    path = folder / name
    path.write_text(content, encoding="utf-8")
    return path


def sections(parts: list[DocumentPart]) -> list[str | None]:
    return [part.section for part in parts]


def make_table_pdf(path: Path, rows: list[list[str]], rotation: int = 0) -> Path:
    """Save a one-page PDF with a line of text above and below a ruled table.

    With a rotation, the content is stored turned and the page is marked as
    rotated, so it still looks upright, like a landscape page in a real PDF.
    """
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((60, 80), "Text above the table")
    for row_number, row in enumerate(rows):
        for column_number, cell in enumerate(row):
            left, top = 60 + column_number * 120, 100 + row_number * 30
            page.draw_rect(pymupdf.Rect(left, top, left + 120, top + 30))
            page.insert_text((left + 5, top + 20), cell)
    page.insert_text((60, 400), "Text below the table")
    if rotation:
        page.set_rotation(360 - rotation)
        page.remove_rotation()
        page.set_rotation(rotation)
    document.save(path)
    return path


def test_tests_never_use_the_real_data_folder(temporary_data_folder: Path) -> None:
    assert config.DATA_DIR == temporary_data_folder
    assert config.MANIFEST_PATH.parent == temporary_data_folder
    assert config.OCR_CACHE_DIR.parent == temporary_data_folder


# --- PDF ---------------------------------------------------------------------
def test_pdf_keeps_page_numbers(kettle_parts: list[DocumentPart]) -> None:
    assert [(part.page, part.kind) for part in kettle_parts] == [
        (1, "text"),
        (2, "text"),
        (2, "table"),
        (3, "text"),
    ]
    assert sections(kettle_parts) == [None] * 4


def test_pdf_table_is_markdown_and_not_repeated_in_the_page_text(
    kettle_parts: list[DocumentPart],
) -> None:
    _, page_text, table, _ = kettle_parts
    assert table.text.splitlines()[:3] == [
        "| Sunlight | Water (litres) | Time (minutes) |",
        "| --- | --- | --- |",
        "| Full sun | 0.5 | 22 |",
    ]
    assert "Boiling times" in page_text.text
    assert "Full sun" not in page_text.text
    assert "Not possible" not in page_text.text


def test_sample_page_text_without_its_table(kettle_parts: list[DocumentPart]) -> None:
    assert kettle_parts[1].text == (
        "Boiling times\nTime needed to boil water at different sunlight levels."
    )


@pytest.mark.parametrize(
    "inside, outside",
    [
        # The table's edge lies inside the word "gloves".
        ("blue wool scarf and glo", "ves"),  # most of the text is in the cell
        ("blue wool scarf and glo", "ves with a very long extra note"),  # most is not
    ],
)
def test_text_that_sticks_out_of_a_table_is_kept_once(
    tmp_path: Path, inside: str, outside: str
) -> None:
    rows = [["Item", "Note"], ["Winter", inside + outside], ["Summer", "red hat"]]
    path = make_table_pdf(tmp_path / "clothes.pdf", rows)

    with pymupdf.open(path) as document:
        right_edge = 60 + 2 * 120
        text = loaders.read_text_outside(document[0], [(60, 100, right_edge, 190)])

    assert text.splitlines() == [
        "Text above the table",
        outside,
        "Text below the table",
    ]


def test_loaded_pdf_keeps_text_that_sticks_out_of_a_table(tmp_path: Path) -> None:
    rows = [["Item", "Note"], ["Winter", "blue wool scarf and gloves"], ["Summer", "hat"]]
    text, table = load_parts(make_table_pdf(tmp_path / "clothes.pdf", rows))

    assert "| Winter | blue wool scarf and glo |" in table.text
    assert text.text.splitlines()[1] == "ves"


def test_full_page_text_still_includes_the_table() -> None:
    with pymupdf.open(SAMPLES / "kettle_manual.pdf") as document:
        assert "Full sun" in loaders.read_full_page_text(document[1])


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_table_is_removed_from_rotated_pages(tmp_path: Path, rotation: int) -> None:
    rows = [["Plant", "Water"], ["Basil", "Daily"], ["Cactus", "Monthly"]]
    path = make_table_pdf(tmp_path / "plants.pdf", rows, rotation)
    text, table = load_parts(path)
    assert "Text above" in text.text and "Text below" in text.text
    assert "Basil" not in text.text
    basil_row = next(row for row in table.text.splitlines() if "Basil" in row)
    assert "Daily" in basil_row and "Monthly" not in basil_row


def test_single_row_box_stays_in_the_page_text(tmp_path: Path) -> None:
    path = make_table_pdf(tmp_path / "box.pdf", [["Remember", "this"]])
    parts = load_parts(path)
    assert [part.kind for part in parts] == ["text"]
    assert "Remember" in parts[0].text


def test_failed_table_detection_keeps_the_page_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(page: pymupdf.Page) -> None:
        raise RuntimeError("broken table")

    monkeypatch.setattr(loaders, "find_page_tables", fail)
    parts = load_parts(SAMPLES / "kettle_manual.pdf")
    assert [part.kind for part in parts] == ["text"] * 3
    assert "Full sun" in parts[1].text
    assert "kettle_manual.pdf, page 1" in caplog.text


def test_joined_letters_become_normal_letters(
    kettle_parts: list[DocumentPart],
) -> None:
    assert "reflector" in kettle_parts[0].text


def test_password_protected_pdf_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "locked.pdf"
    document = pymupdf.open()
    document.new_page()
    document.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret")
    with pytest.raises(ValueError, match="password"):
        load_parts(path)


def test_damaged_pdf_is_an_error(tmp_path: Path) -> None:
    path = write_file(tmp_path, "damaged.pdf", "this is not a PDF")
    with pytest.raises(ValueError, match="not a real PDF"):
        load_parts(path)


# --- DOCX --------------------------------------------------------------------
def test_docx_is_split_by_heading() -> None:
    parts = load_parts(SAMPLES / "library_rules.docx")
    assert sections(parts) == [
        "நூலக விதிகள்",
        "திறந்திருக்கும் நேரம்",
        "புத்தகம் கடன் பெறுதல்",
        "தாமதக் கட்டணம்",
    ]
    assert all(part.page is None and part.kind == "text" for part in parts)
    assert parts[1].text.startswith("திறந்திருக்கும் நேரம்\n")


def test_docx_table_is_its_own_part_under_its_heading(tmp_path: Path) -> None:
    document = docx.Document()
    document.add_paragraph("Before any heading")
    document.add_heading("Prices", level=2)
    document.add_paragraph("All prices are in rupees.")
    table = document.add_table(rows=2, cols=2)
    for number, text in enumerate(["Item", "Price", "Tea | milk", "10\n20"]):
        table.cell(number // 2, number % 2).text = text
    document.add_paragraph("Prices may change.")
    path = tmp_path / "prices.docx"
    document.save(str(path))

    before, text, table_part = load_parts(path)
    assert before == DocumentPart("Before any heading", "text")
    assert text.text == "Prices\nAll prices are in rupees.\nPrices may change."
    assert (table_part.kind, table_part.section) == ("table", "Prices")
    assert table_part.text == (
        "| Item | Price |\n| --- | --- |\n| Tea \\| milk | 10 20 |"
    )


def test_docx_single_cell_box_stays_in_the_text(tmp_path: Path) -> None:
    document = docx.Document()
    document.add_table(rows=1, cols=1).cell(0, 0).text = "A boxed note"
    path = tmp_path / "box.docx"
    document.save(str(path))
    assert load_parts(path) == [DocumentPart("A boxed note", "text")]


def test_docx_merged_cells_are_not_repeated(tmp_path: Path) -> None:
    document = docx.Document()
    table = document.add_table(rows=3, cols=3)
    texts = ["Opening hours", "", "Note", "Mon", "9", "", "Tue", "10", "x"]
    for number, text in enumerate(texts):
        table.cell(number // 3, number % 3).text = text
    table.cell(0, 0).merge(table.cell(0, 1))  # across two columns
    table.cell(0, 2).merge(table.cell(1, 2))  # across two rows
    path = tmp_path / "merged.docx"
    document.save(str(path))

    (part,) = load_parts(path)
    assert part.text == (
        "| Opening hours |  | Note |\n| --- | --- | --- |\n"
        "| Mon | 9 |  |\n| Tue | 10 | x |"
    )


@pytest.mark.parametrize("rows, columns", [(1, 3), (3, 1)])
def test_docx_merged_box_is_not_repeated(
    tmp_path: Path, rows: int, columns: int
) -> None:
    document = docx.Document()
    table = document.add_table(rows=rows, cols=columns)
    table.cell(0, 0).merge(table.cell(rows - 1, columns - 1)).text = "A boxed note"
    path = tmp_path / "box.docx"
    document.save(str(path))
    assert load_parts(path) == [DocumentPart("A boxed note", "text")]


def test_docx_row_that_skips_columns_stays_under_its_headers(tmp_path: Path) -> None:
    document = docx.Document()
    table = document.add_table(rows=2, cols=3)
    for number, text in enumerate(["Day", "Opens", "Closes", "gone", "9", "17"]):
        table.cell(number // 3, number % 3).text = text
    row = table.rows[1]._tr  # Word marks a skipped first column with gridBefore
    row.remove(row.tc_lst[0])
    skipped = OxmlElement("w:gridBefore")
    skipped.set(qn("w:val"), "1")
    row.get_or_add_trPr().append(skipped)
    path = tmp_path / "skipped.docx"
    document.save(str(path))

    (part,) = load_parts(path)
    assert part.text == "| Day | Opens | Closes |\n| --- | --- | --- |\n|  | 9 | 17 |"


def test_docx_table_inside_a_cell_is_kept_in_the_cell(tmp_path: Path) -> None:
    document = docx.Document()
    table = document.add_table(rows=2, cols=2)
    for number, text in enumerate(["Plant", "Care", "Basil", "Daily:"]):
        table.cell(number // 2, number % 2).text = text
    inner = table.cell(1, 1).add_table(rows=1, cols=2)
    inner.cell(0, 0).text, inner.cell(0, 1).text = "Water", "Light"
    inner.cell(0, 1).add_table(rows=1, cols=1).cell(0, 0).text = "Shade"
    path = tmp_path / "nested.docx"
    document.save(str(path))

    (part,) = load_parts(path)
    assert part.text == (
        "| Plant | Care |\n| --- | --- |\n| Basil | Daily: Water Light Shade |"
    )


def test_docx_styles_in_a_circle_are_normal_text(tmp_path: Path) -> None:
    document = docx.Document()
    first = document.styles.add_style("First", WD_STYLE_TYPE.PARAGRAPH)
    second = document.styles.add_style("Second", WD_STYLE_TYPE.PARAGRAPH)
    first.base_style, second.base_style = second, first
    document.add_paragraph("Just text", style="First")
    path = tmp_path / "circle.docx"
    document.save(str(path))
    assert load_parts(path) == [DocumentPart("Just text", "text")]


# --- MD and TXT --------------------------------------------------------------
def test_markdown_is_split_by_heading() -> None:
    parts = load_parts(SAMPLES / "train_guide.md")
    assert sections(parts) == [
        "नीलगिरि खिलौना रेल यात्रा गाइड",
        "समय सारणी",
        "टिकट",
        "सामान",
    ]
    assert parts[2].text.startswith("## टिकट")
    assert "120 रुपये" in parts[2].text


def test_txt_is_split_by_heading() -> None:
    parts = load_parts(SAMPLES / "garden_notes.txt")
    assert sections(parts) == ["Rooftop garden notes", "Watering", "Compost", "Pests"]


def test_text_before_the_first_heading_has_no_section(tmp_path: Path) -> None:
    path = write_file(tmp_path, "a.txt", "Intro\n#hashtag\n# Real heading #\nBody")
    parts = load_parts(path)
    assert sections(parts) == [None, "Real heading"]
    assert parts[0].text == "Intro\n#hashtag"


def test_comments_in_code_blocks_are_not_headings(tmp_path: Path) -> None:
    content = "# Setup\n````python\n# comment\n```\n# still code\n````\n# Next\n"
    path = write_file(tmp_path, "code.md", content)
    assert sections(load_parts(path)) == ["Setup", "Next"]


def test_inline_code_does_not_hide_later_headings(tmp_path: Path) -> None:
    path = write_file(tmp_path, "inline.md", "# One\n```code```\n# Two\ntext")
    assert sections(load_parts(path)) == ["One", "Two"]


def test_windows_byte_order_mark_does_not_hide_the_first_heading(tmp_path: Path) -> None:
    path = write_file(tmp_path, "bom.md", "\ufeff# First\ntext")
    assert sections(load_parts(path)) == ["First"]


def test_text_file_with_unknown_encoding_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "old.txt"
    path.write_bytes(b"caf\xe9")
    with pytest.raises(ValueError, match="UTF-8"):
        load_parts(path)


def test_empty_file_has_no_parts(tmp_path: Path) -> None:
    assert load_parts(write_file(tmp_path, "empty.md", " \n\n")) == []


def test_unsupported_file_type_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        load_parts(tmp_path / "photo.jpg")
