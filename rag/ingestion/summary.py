"""The details of one ingest run, and the summary shown at its end."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from rag import config
from rag.contracts import ChunkKind, Language

Pages = Mapping[str, tuple[int, ...]]  # page numbers by file


@dataclass(frozen=True)
class RunDetails:
    """What one run did, and what the index looks like after it."""

    added: tuple[str, ...]
    changed: tuple[str, ...]
    moved: tuple[str, ...]
    removed: tuple[str, ...]
    unchanged: tuple[str, ...]
    failed: Mapping[str, str]  # the reason by path
    skipped_pages: Pages  # without the timed-out pages
    timed_out_pages: Pages
    files_without_text: tuple[str, ...]  # in the whole index
    # In the whole index. None when it was not counted in this run.
    cut_off_chunks: Counter[tuple[Language, ChunkKind]] | None

    @property
    def is_empty(self) -> bool:
        """Tell whether there are no documents at all."""
        files = (self.added, self.changed, self.moved, self.removed, self.unchanged)
        return not any(files) and not self.failed


def format_summary(
    details: RunDetails, docs_dir: Path, seconds: float, log_path: Path | None
) -> str:
    """Return the text shown at the end of a run."""
    if details.is_empty:
        extensions = ", ".join(config.SUPPORTED_EXTENSIONS)
        return (
            f"There is nothing to index. Put files ({extensions}) in {docs_dir} "
            "and run this command again."
        )
    lines = [
        "",
        "This run",
        f"  Added:     {len(details.added)}",
        f"  Changed:   {len(details.changed)}",
        *format_list("Moved:    ", details.moved),
        *format_list("Removed:  ", details.removed),
        f"  Unchanged: {len(details.unchanged)}",
        *format_list(
            "Failed:   ", [f"{path}: {why}" for path, why in details.failed.items()]
        ),
        *format_pages("Skipped OCR pages (unclear or failed):", details.skipped_pages),
        *format_pages("Timed-out OCR pages:", details.timed_out_pages),
        f"  Time:      {format_time(seconds)}",
        "",
        "Whole index",
        *format_list("Files without searchable text:", details.files_without_text),
        *format_cut_off_chunks(details.cut_off_chunks),
    ]
    if log_path:
        lines += ["", f"Problems are listed in {log_path}"]
    return "\n".join(lines)


def format_list(title: str, items: Sequence[str]) -> list[str]:
    """Return a line with the number of items, then one line for each item."""
    return [f"  {title} {len(items)}", *(f"    - {item}" for item in items)]


def format_pages(title: str, pages: Pages) -> list[str]:
    """Return a line with the number of pages, then the pages of each file."""
    total = sum(len(numbers) for numbers in pages.values())
    lines = [f"  {title} {total}"]
    for path, numbers in pages.items():
        lines.append(f"    - {path}: page {', '.join(str(n) for n in numbers)}")
    return lines


def format_cut_off_chunks(
    counts: Counter[tuple[Language, ChunkKind]] | None,
) -> list[str]:
    """Return how many chunks are too long for the model, by language and kind."""
    if counts is None:
        return []
    title = f"Chunks over {config.EMBEDDING_MAX_TOKENS} tokens (the end is cut off):"
    lines = [f"  {title} {counts.total()}"]
    for (lang, kind), count in sorted(counts.items()):
        lines.append(f"    - {lang}, {kind}: {count}")
    return lines


def format_time(seconds: float) -> str:
    """Return a time such as "1 h 5 min 9 s"."""
    minutes, rest = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} h {minutes} min {rest} s"
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"
