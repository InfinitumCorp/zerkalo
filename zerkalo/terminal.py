"""Keep text from models and files from driving the terminal it is printed to."""

from __future__ import annotations

import re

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
