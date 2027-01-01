"""Short messages for the screen and the error log."""

import sys

MAX_REASON_LENGTH = 200


def show(text: str = "") -> None:
    """Print a text, whatever letters the screen or output file supports.

    On Windows, output sent to a file often cannot hold Tamil or Hindi letters.
    Those are then written as codes such as \\u0b85 instead of crashing.
    """
    encoding = sys.stdout.encoding or "utf-8"
    printable = text.encode(encoding, errors="backslashreplace").decode(encoding)
    print(printable, flush=True)


def describe_error(error: BaseException) -> str:
    """Return the first line of an error message, or the kind of error without one."""
    lines = str(error).strip().splitlines()
    return lines[0][:MAX_REASON_LENGTH] if lines else type(error).__name__
