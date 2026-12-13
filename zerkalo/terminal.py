"""Keep text from models and files from driving the terminal it is printed to."""

from __future__ import annotations

import builtins
import os
import re
import sys
from typing import Any

# Everything in C0 and C1 except tab and newline, plus DEL. ESC and the one-byte CSI/OSC (U+009B, U+009D)
# start sequences that can rewrite lines already on screen, retitle the window or set the clipboard.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
# json.dumps escapes C0 itself but leaves DEL and C1 as they are when ensure_ascii is off.
_JSON_RAW = re.compile(r"[\x7f-\x9f]")


def printable(text: str) -> str:
    """``text`` with control characters shown as U+FFFD. Windows line ends become plain newlines."""
    return _CONTROL.sub("�", text.replace("\r\n", "\n"))


def printable_json(text: str) -> str:
    """``printable`` for ``json.dumps`` output: escaped rather than replaced, so scripts read the same data."""
    return _JSON_RAW.sub(lambda m: f"\\u{ord(m[0]):04x}", text)


def _discard(stream: Any) -> None:
    """Point a stream whose reader has gone at the null device, so later writes and the exit flush succeed."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, stream.fileno())
        finally:
            os.close(devnull)
    except (AttributeError, OSError, ValueError):  # no real file behind the stream: nothing to redirect
        pass


def emit(*values: Any, file: Any = None, **kwargs: Any) -> None:
    """``print`` that outlives its reader: ``zerkalo compare --report | head`` must still write the reports."""
    stream = sys.stdout if file is None else file
    try:
        builtins.print(*values, file=stream, **kwargs)
    except BrokenPipeError:
        _discard(stream)


def flush_output() -> None:
    """Flush what is still buffered; a reader that left early is not an error."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except BrokenPipeError:
            _discard(stream)
        except (AttributeError, ValueError):  # no stream (pythonw) or already closed
            pass
