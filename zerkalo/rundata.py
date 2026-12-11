"""Read the JSON files a finished run wrote, with clear errors when one is damaged."""

from __future__ import annotations

import errno
import json
import math
import functools
import os
from pathlib import Path


class RunDataError(ValueError):
    """A saved run file exists but is not valid JSON or lacks fields the command needs."""


SUMMARY_KEYS = (
    "scenario", "proposition", "goal", "premise", "segments", "baseline_support", "final_support",
    "support_delta", "final_oppose", "exposure", "tipping_round", "agents", "llm_agents", "rounds",
    "top_posts", "biggest_movers",
)
TIMELINE_KEYS = ("round", "support", "oppose", "exposed")
AGENT_KEYS = ("id", "name", "age", "occupation", "city", "segment", "initial_stance", "stance")


@functools.lru_cache(maxsize=1)
def _umask() -> int:
    """The process umask (only readable by setting it, so set it straight back). Read once:
    briefly changing a process-wide setting on every write would race other threads' file creation."""
    old = os.umask(0o022)
    os.umask(old)
    return old


def ensure_dir(path: Path) -> Path:
    """mkdir -p that names the real problem when a file sits where a folder should be.
    Windows reports that as "Cannot create a file when that file already exists" (or "cannot find
    the path" when the file is higher up), which reads like a bug in the program."""
    path = Path(path)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except (FileExistsError, FileNotFoundError, NotADirectoryError) as e:
        for p in (path, *path.parents):
            if p.exists() and not p.is_dir():
                raise NotADirectoryError(errno.ENOTDIR, "a file is in the way of this folder", str(p)) from e
        raise
    return path


def write_text_atomic(path: Path, text: str) -> None:
    """Write beside the target and swap in, so an interrupted write never leaves a half-written file."""
    import tempfile

    path = Path(path)
    if path.is_dir():
        # os.replace onto a folder fails with "Access is denied" naming the hidden temp file
        # (Windows) — name the real problem and the real path instead.
        raise IsADirectoryError(errno.EISDIR, "a folder is in the way of this file", str(path))
    # A unique temp name: two `report` runs on one folder must not write into each other's file.
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:  # same newlines as write_text
            f.write(text)
        # mkstemp creates the file owner-only (0600); give it the mode write_text would (0666 minus
        # the umask) so reports stay readable by whoever could read them before.
        os.chmod(tmp, 0o666 & ~_umask())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path: Path, kind: type):
    """Parse one run file. Missing files raise FileNotFoundError; damaged ones raise RunDataError."""
    path = Path(path)
    try:
        # utf-8-sig: a run file re-saved by an editor or PowerShell often starts with a BOM.
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise
    except OSError as exc:  # a folder where the file should be, or no permission to read it
        raise RunDataError(f"{path} cannot be read: {exc.strerror or exc}") from exc
    except ValueError as exc:
        # UnicodeDecodeError and JSONDecodeError are ValueErrors; so is the bare one json raises for an
        # integer over 4300 digits, which escaped report/interview as a traceback.
        raise RunDataError(f"{path} is not valid JSON: {exc}") from exc
    except RecursionError as exc:  # json raises this (not a ValueError) for arrays/objects nested thousands deep
        raise RunDataError(f"{path} is not valid JSON: nested too deeply") from exc
    if not isinstance(data, kind):
        raise RunDataError(f"{path} must contain a JSON {'object' if kind is dict else 'list'}")
    return data


def require_keys(item, keys: tuple[str, ...], where: str) -> None:
    if not isinstance(item, dict):
        raise RunDataError(f"{where} entry must be a JSON object")
    missing = [k for k in keys if k not in item]
    if missing:
        raise RunDataError(f"{where} is missing: {', '.join(missing)}")


_SUMMARY_NUMBERS = ("baseline_support", "final_support", "support_delta", "final_oppose", "exposure",
                    "agents", "llm_agents", "rounds")
_SEGMENT_NUMBERS = ("n", "initial", "final")
_POST_KEYS = ("author", "round", "engagement", "stance", "text")
_POST_NUMBERS = ("round", "engagement", "stance")


def _is_number(v) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:  # an int too large for a float (a 400-digit "rounds" in a hand-edited file)
        return False


def _numbers(item: dict, keys: tuple[str, ...], where: str) -> None:
    bad = [k for k in keys if not _is_number(item[k])]
    if bad:
        raise RunDataError(f"{where}: {', '.join(bad)} must be {'a number' if len(bad) == 1 else 'numbers'}")


def _strings(item: dict, keys: tuple[str, ...], where: str) -> None:
    bad = [k for k in keys if not isinstance(item[k], str)]
    if bad:
        raise RunDataError(f"{where}: {', '.join(bad)} must be {'text' if len(bad) == 1 else 'text fields'}")


def check_summary(summary: dict, where: str) -> None:
    """Shape a report needs from summary.json (beyond key presence)."""
    require_keys(summary, SUMMARY_KEYS, where)
    _numbers(summary, _SUMMARY_NUMBERS, where)
    _strings(summary, ("scenario", "proposition", "goal"), where)
    # The report prints tipping_round straight into a Markdown table row: text with a pipe or a
    # newline in a hand-edited file would split the row. The simulation writes a round number or null.
    if summary["tipping_round"] is not None and not _is_number(summary["tipping_round"]):
        raise RunDataError(f"{where}: tipping_round must be a number or null")
    if summary["premise"] is not None and not isinstance(summary["premise"], dict):
        raise RunDataError(f"{where}: premise must be an object or null")
    if summary["premise"]:
        bad = [k for k in ("label", "text") if k in summary["premise"] and not isinstance(summary["premise"][k], str)]
        if bad:
            raise RunDataError(f"{where}: premise {', '.join(bad)} must be text")
    if not isinstance(summary["segments"], dict):
        raise RunDataError(f"{where}: segments must be an object")
    for name, seg in summary["segments"].items():
        require_keys(seg, _SEGMENT_NUMBERS, f"{where} segment {name!r}")
        _numbers(seg, _SEGMENT_NUMBERS, f"{where} segment {name!r}")
    for key in ("top_posts", "biggest_movers"):
        if not isinstance(summary[key], list):
            raise RunDataError(f"{where}: {key} must be a list")
    for i, post in enumerate(summary["top_posts"]):
        require_keys(post, _POST_KEYS, f"{where} top_posts[{i}]")
        _numbers(post, _POST_NUMBERS, f"{where} top_posts[{i}]")
        _strings(post, ("author", "text"), f"{where} top_posts[{i}]")


def check_timeline(timeline: list, where: str) -> None:
    if not timeline:
        raise RunDataError(f"{where} has no rounds")
    for i, t in enumerate(timeline):
        require_keys(t, TIMELINE_KEYS, f"{where} round {i}")
        _numbers(t, TIMELINE_KEYS, f"{where} round {i}")
