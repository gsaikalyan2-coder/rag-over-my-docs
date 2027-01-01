"""Write the warnings and errors of an ingest run to INGEST_ERRORS_PATH."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from rag import config
from rag.ingestion.messages import show


class ErrorLog(logging.FileHandler):
    """Adds lines to the error log. The file is only made when it is needed."""

    def __init__(self) -> None:
        super().__init__(
            config.INGEST_ERRORS_PATH,
            mode="a",
            encoding="utf-8",
            delay=True,
            errors="backslashreplace",
        )
        self.setLevel(logging.WARNING)
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.is_used = False
        self.is_broken = False

    def emit(self, record: logging.LogRecord) -> None:
        """Write one line. A log that cannot be written never stops the run."""
        self.is_used = True
        try:
            config.INGEST_ERRORS_PATH.parent.mkdir(parents=True, exist_ok=True)
            super().emit(record)
        except OSError:
            self.handleError(record)

    def handleError(self, record: logging.LogRecord) -> None:
        """Report a line that could not be written, without printing a long trace."""
        self.report_problem()

    def close(self) -> None:
        """Close the file. An error here never hides the result of the run."""
        try:
            super().close()
        except Exception:  # like a failed write: only the log has a problem
            self.report_problem()

    def report_problem(self) -> None:
        """Say once that the log does not work."""
        if not self.is_broken:
            show(f"The error log cannot be written: {config.INGEST_ERRORS_PATH}")
        self.is_broken = True


@contextmanager
def open_error_log() -> Iterator[ErrorLog]:
    """Collect the warnings and errors of all our modules inside the `with` block."""
    error_log = ErrorLog()
    our_modules = logging.getLogger("rag")
    our_modules.addHandler(error_log)
    try:
        yield error_log
    finally:
        our_modules.removeHandler(error_log)
        error_log.close()
