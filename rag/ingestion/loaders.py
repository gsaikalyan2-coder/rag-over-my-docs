"""Read PDF, DOCX, MD and TXT files into parts that can be cited.

A part is one PDF page, one section under a heading, or one table. PDF pages
with little or garbled text are read with OCR. Nothing is cut into chunks here;
the chunker does that later.
"""

import logging
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from zipfile import BadZipFile

import docx
import pymupdf
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table as DocxTable
from docx.table import _Cell as DocxCell
from docx.text.paragraph import Paragraph

from rag import config
from rag.contracts import ChunkKind, Language
from rag.ingestion import ocr
from rag.ingestion.garbled import get_broken_share, get_old_font_share, is_garbled
from rag.ingestion.messages import describe_error

logger = logging.getLogger(__name__)

Rows = list[list[str]]
Box = tuple[float, float, float, float]  # left, top, right, bottom

HEADING_PATTERN = re.compile(r"^ {0,3}#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
CODE_FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")

# PDFs often store "fl" as one joined character, so a search for "reflector"
# would miss it. These are written back as normal letters.
LIGATURES = str.maketrans(
    {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
)


@dataclass(frozen=True)
class DocumentPart:
    """Text from one place in a document, with what is needed to cite it."""

    text: str
    kind: ChunkKind
    page: int | None = None  # starts at 1; None for DOCX, MD and TXT
    section: str | None = None  # heading; None for PDF or before the first heading
    lang: Language | None = None  # only set when the letters would mislead


@dataclass(frozen=True)
class LoadedDocument:
    """All parts of one file, and what happened to its pages that needed OCR."""

    parts: tuple[DocumentPart, ...]
    ocr_pages: tuple[int, ...] = ()  # pages that use the OCR text
    skipped_pages: tuple[int, ...] = ()  # rejected, failed or timed out
    timed_out_pages: tuple[int, ...] = ()  # also listed in skipped_pages


OcrStatus = Literal["not needed", "used", "rejected", "timed out"]


@dataclass(frozen=True)
class LoadedPage:
    """The parts of one PDF page."""

    number: int
    parts: tuple[DocumentPart, ...]
    ocr_status: OcrStatus = "not needed"


def load_document(
    path: Path, on_ocr_page: ocr.OcrProgress | None = None
) -> LoadedDocument:
    """Read one file into parts, in reading order.

    `on_ocr_page` is called before each PDF page that Tesseract must read.

    Raises an exception when the file cannot be read; the caller logs it and
    continues with the next file.
    """
    extension = path.suffix.lower()
    if extension == ".pdf":
        return load_pdf(path, on_ocr_page)
    if extension == ".docx":
        return LoadedDocument(tuple(load_docx(path)))
    if extension in (".md", ".txt"):
        return LoadedDocument(tuple(load_text_file(path)))
    raise ValueError(f"Unsupported file type: {path.name}")


# --- PDF ---------------------------------------------------------------------
def load_pdf(
    path: Path, on_ocr_page: ocr.OcrProgress | None = None
) -> LoadedDocument:
    """Read a PDF page by page. Each table becomes its own part."""
    file_hash = ocr.hash_file(path)
    pages: list[LoadedPage] = []
    with open_pdf(path) as document:
        if document.needs_pass:
            raise ValueError(f"The PDF is password protected: {path.name}")
        for page in document:
            if page.rotation:
                # Table and text positions only agree on an upright page. This
                # changes the page in memory, never the file.
                page.remove_rotation()
            pages.append(read_page(page, path.name, file_hash, on_ocr_page))

    skipped = [page for page in pages if page.ocr_status in ("rejected", "timed out")]
    return LoadedDocument(
        parts=tuple(part for page in pages for part in page.parts),
        ocr_pages=tuple(page.number for page in pages if page.ocr_status == "used"),
        skipped_pages=tuple(page.number for page in skipped),
        timed_out_pages=tuple(
            page.number for page in skipped if page.ocr_status == "timed out"
        ),
    )


def open_pdf(path: Path) -> pymupdf.Document:
    """Open a PDF, with a clear error when it is damaged."""
    try:
        return pymupdf.open(path)
    except pymupdf.FileDataError as error:  # also raised for an empty file
        raise ValueError("The file is damaged or not a real PDF") from error


def read_page(
    page: pymupdf.Page,
    file_name: str,
    file_hash: str,
    on_ocr_page: ocr.OcrProgress | None = None,
) -> LoadedPage:
    """Read one page, with OCR when its text is missing or garbled.

    The decision uses the full page text, including the text inside tables.
    Otherwise a page with only a table would go to OCR by mistake.
    """
    text = read_full_page_text(page)
    old_font_share = get_old_font_share(page)
    garbled = is_garbled(text, old_font_share)
    if garbled or len(text) < config.OCR_MIN_TEXT_CHARS:
        return read_ocr_page(
            page, file_name, file_hash, text, garbled, old_font_share, on_ocr_page
        )
    return LoadedPage(page.number + 1, tuple(read_normal_page(page, file_name, text)))


def read_ocr_page(
    page: pymupdf.Page,
    file_name: str,
    file_hash: str,
    original: str,
    garbled: bool,
    old_font_share: float,
    on_ocr_page: ocr.OcrProgress | None = None,
) -> LoadedPage:
    """Use the OCR text of a page, or keep its original text when OCR is worse."""
    page_number = page.number + 1
    is_old_font = old_font_share >= config.LEGACY_FONT_MIN_SHARE
    status: OcrStatus = "rejected"
    try:
        result = ocr.read_page_with_ocr(page, file_hash, on_ocr_page)
        problem = ocr.find_low_confidence(result)
        if garbled and not problem:
            # Text in an old font looks like Latin letters, but all of it is wrong.
            broken = max(get_broken_share(original), old_font_share if is_old_font else 0)
            problem = ocr.find_worse_text(result, original, broken)
        if not problem:
            part = DocumentPart(clean_text(result.text), "ocr", page=page_number)
            return LoadedPage(page_number, (part,), "used")
    except ocr.OcrTimeoutError:
        status, problem = "timed out", "OCR took too long"
    except ocr.OcrError as error:
        problem = f"OCR failed: {error}"

    logger.warning("OCR skipped: %s, page %s: %s", file_name, page_number, problem)
    if not original:
        return LoadedPage(page_number, (), status)
    lang: Language | None = "hi" if is_old_font else None
    part = DocumentPart(original, "text", page=page_number, lang=lang)
    return LoadedPage(page_number, (part,), status)


def read_normal_page(
    page: pymupdf.Page, file_name: str, full_text: str
) -> list[DocumentPart]:
    """Return the page text without its tables, then one part for each table."""
    page_number = page.number + 1
    try:
        tables, table_cells = find_page_tables(page)
    except Exception as error:  # table detection must never cost us the page text
        problem = describe_error(error)
        logger.warning(
            "Table detection failed: %s, page %s: %s", file_name, page_number, problem
        )
        tables, table_cells = [], []

    text = read_text_outside(page, table_cells) if tables else full_text
    parts = [DocumentPart(text, "text", page=page_number)] if text else []
    for table in tables:
        parts.append(DocumentPart(table, "table", page=page_number))
    return parts


def read_full_page_text(page: pymupdf.Page) -> str:
    """Return all text of the page, including the text inside tables."""
    return clean_text(page.get_text())


def find_page_tables(page: pymupdf.Page) -> tuple[list[str], list[Box]]:
    """Return the page's tables as markdown, and the boxes of all their cells."""
    tables: list[str] = []
    table_cells: list[Box] = []
    for table in page.find_tables().tables:
        rows = [[cell or "" for cell in row] for row in table.extract()]
        cells = list(table.cells)
        if table.header.external:  # the header row sits above the detected table
            rows.insert(0, [name or "" for name in table.header.names])
            cells.extend(table.header.cells)
        if not is_real_table(rows):
            continue
        tables.append(rows_to_markdown(rows))
        table_cells.extend(tuple(cell) for cell in cells if cell)
    return tables, table_cells


def read_text_outside(page: pymupdf.Page, boxes: Sequence[Box]) -> str:
    """Return the page text, leaving out every letter that lies in a box.

    The tables are also read letter by letter. So a text that runs past the edge
    of a table is split there: no letter is lost and none is stored twice.
    """
    lines: list[str] = []
    content = page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_TEXT)
    for block in content["blocks"]:
        for line in block["lines"]:
            letters = [letter for span in line["spans"] for letter in span["chars"]]
            kept = [a["c"] for a in letters if not is_inside(a["bbox"], boxes)]
            if kept:
                lines.append("".join(kept))
    return clean_text("\n".join(lines))


def is_inside(letter: Box, boxes: Sequence[Box]) -> bool:
    """Tell whether the centre of a letter lies in one of the boxes."""
    x = (letter[0] + letter[2]) / 2
    y = (letter[1] + letter[3]) / 2
    return any(
        left <= x <= right and top <= y <= bottom for left, top, right, bottom in boxes
    )


# --- DOCX --------------------------------------------------------------------
def load_docx(path: Path) -> list[DocumentPart]:
    """Read a Word file by heading. Each table becomes its own part."""
    parts: list[DocumentPart] = []
    section: str | None = None
    lines: list[str] = []
    tables: list[str] = []

    try:
        document = docx.Document(str(path))
    except (PackageNotFoundError, BadZipFile) as error:
        raise ValueError("The file is damaged or not a real Word file") from error
    for item in document.iter_inner_content():
        if isinstance(item, DocxTable):
            rows = read_docx_rows(item)
            if is_real_table(rows):
                tables.append(rows_to_markdown(rows))
            else:  # a box around text, not a table
                lines.extend(cell for row in rows for cell in row if cell)
        elif is_docx_heading(item):
            parts.extend(make_section_parts(section, lines, tables))
            section, lines, tables = clean_text(item.text), [item.text], []
        else:
            lines.append(item.text)
    parts.extend(make_section_parts(section, lines, tables))
    return parts


def read_docx_rows(table: DocxTable) -> Rows:
    """Return the text of all cells, with the text of a merged cell only once.

    python-docx returns a merged cell for every column and row it covers. The
    repeats become empty, and so do columns that a row skips at its start. This
    keeps the values under the right headers.
    """
    seen = set()
    rows: Rows = []
    for row in table.rows:
        texts = [""] * row.grid_cols_before
        for cell in row.cells:
            # _tc is the cell's XML element, the same one for every repeat.
            texts.append("" if cell._tc in seen else read_docx_cell(cell))
            seen.add(cell._tc)
        rows.append(texts)
    return rows


def read_docx_cell(cell: DocxCell) -> str:
    """Return the text of a cell, including the text of tables inside it."""
    lines: list[str] = []
    for item in cell.iter_inner_content():
        if isinstance(item, DocxTable):
            for row in read_docx_rows(item):
                lines.append(" ".join(text for text in row if text))
        else:
            lines.append(item.text)
    return "\n".join(lines)


def is_docx_heading(paragraph: Paragraph) -> bool:
    """Tell whether a paragraph uses a Title or Heading style, or one based on it."""
    if not paragraph.text.strip():
        return False
    style = paragraph.style
    seen: set[str] = set()  # damaged files can have styles based on each other
    while style is not None and style.style_id not in seen:
        seen.add(style.style_id)
        name = style.name or ""
        if name == "Title" or name.startswith("Heading "):
            return True
        style = style.base_style
    return False


# --- MD and TXT --------------------------------------------------------------
def load_text_file(path: Path) -> list[DocumentPart]:
    """Read an MD or TXT file, split at its `#` headings."""
    try:
        content = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"Not a UTF-8 text file: {path.name}") from error

    parts: list[DocumentPart] = []
    section: str | None = None
    lines: list[str] = []
    is_markdown = path.suffix.lower() == ".md"
    for line, is_code in mark_code_lines(content.splitlines(), is_markdown):
        heading = "" if is_code else read_heading(line)
        if heading:
            parts.extend(make_section_parts(section, lines, []))
            section, lines = heading, []
        lines.append(line)
    parts.extend(make_section_parts(section, lines, []))
    return parts


def read_heading(line: str) -> str:
    """Return the heading text of a line like `## Tickets`, or "" for other lines."""
    match = HEADING_PATTERN.match(line)
    return clean_text(match.group(1)) if match else ""


def mark_code_lines(lines: Sequence[str], is_markdown: bool) -> Iterator[tuple[str, bool]]:
    """Yield each line and whether it belongs to a markdown code block.

    A `# comment` in a code block is not a heading. TXT files have no code blocks.
    """
    open_fence = ""
    for line in lines:
        fence = CODE_FENCE_PATTERN.match(line) if is_markdown else None
        if open_fence:
            yield line, True
            # Only the same marker, at least as long and alone on its line, closes.
            if fence and fence[1].startswith(open_fence) and not fence[2].strip():
                open_fence = ""
        else:
            # "```code```" on one line is inline code, not the start of a block.
            if fence and not (fence[1][0] == "`" and "`" in fence[2]):
                open_fence = fence[1]
            yield line, bool(open_fence)


# --- Shared helpers ----------------------------------------------------------
def make_section_parts(
    section: str | None, lines: Sequence[str], tables: Sequence[str]
) -> list[DocumentPart]:
    """Return the text of one section, then its tables. Empty text is left out."""
    text = clean_text("\n".join(lines))
    parts = [DocumentPart(text, "text", section=section)] if text else []
    for table in tables:
        parts.append(DocumentPart(table, "table", section=section))
    return parts


def is_real_table(rows: Rows) -> bool:
    """Tell a table from a simple box: enough rows and columns, and some text."""
    has_text = any(cell.strip() for row in rows for cell in row)
    has_columns = any(len(row) >= config.TABLE_MIN_COLS for row in rows)
    return has_text and has_columns and len(rows) >= config.TABLE_MIN_ROWS


def rows_to_markdown(rows: Rows) -> str:
    """Write table rows as a markdown table. The first row is the header."""
    width = max(len(row) for row in rows)
    lines: list[str] = []
    for row in rows:
        # Line breaks and | inside a cell would break the table.
        cells = [" ".join(clean_text(cell).split()).replace("|", r"\|") for cell in row]
        cells = cells + [""] * (width - len(cells))
        lines.append("| " + " | ".join(cells) + " |")
    lines.insert(1, "|" + " --- |" * width)
    return "\n".join(lines)


def clean_text(text: str) -> str:
    """Split joined letters such as "ﬂ" and remove empty space at both ends."""
    return text.translate(LIGATURES).strip()
