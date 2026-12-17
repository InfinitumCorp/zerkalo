"""A finished run as spreadsheets: timeline.csv, agents.csv and posts.csv."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

from . import inf5
from .rundata import (AGENT_KEYS, RunDataError, _is_number, _swap_in, check_timeline, ensure_dir, read_json, read_text,
                      require_keys, write_text_atomic)
from .schemas import scrub

TIMELINE_COLUMNS = ("round", "support", "oppose", "neutral", "mean", "polarization", "exposed", "posts", "reposts")
AGENT_COLUMNS = ("id", "name", "segment", "age", "occupation", "city", "is_llm", "influence", "certainty",
                 "susceptibility", "activity", "initial_stance", "stance", "change")
POST_COLUMNS = ("id", "round", "author", "author_name", "kind", "stance", "parent", "root", "premise", "likes",
                "reposts", "comments", "text")

# Excel and friends run a cell that starts like this as a formula, and names and posts are written by a model.
# The full-width forms count too: some spreadsheet locales read them as the ASCII signs.
_FORMULA = ("=", "+", "-", "@", "\t", "\r", "\n", "\uff1d", "\uff0b", "\uff0d", "\uff20")
# Where the list separator is ";" (Russian and most European Excel) a comma-separated file is split
# on ";", and a tab or line end can start a new cell too: a formula in mid-text needs the same guard.
_INNER_FORMULA = re.compile("([;\\t\\r\\n])(?=[=+@\\uff1d\\uff0b\\uff0d\\uff20-])")
# A file separated by ";" or tab may still be opened where the separator is ",", so "," counts there too.
_INNER_FORMULA_OR_COMMA = re.compile("([,;\\t\\r\\n])(?=[=+@\\uff1d\\uff0b\\uff0d\\uff20-])")

DELIMITERS = {"comma": ",", "semicolon": ";", "tab": "\t"}


def _cell(v, delimiter=","):
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        v = json.dumps(v, ensure_ascii=False)
    # Spreadsheets that separate with ";" use a decimal comma, and read 1.5 as a date or as text.
    if delimiter == ";" and isinstance(v, float):
        return str(v).replace(".", ",")
    if isinstance(v, str):
        guard = _INNER_FORMULA if delimiter == "," else _INNER_FORMULA_OR_COMMA
        v = guard.sub(r"\1'", v)
        if v.startswith(_FORMULA):
            return "'" + v
    return v


def to_csv(columns, rows, delimiter: str = ",") -> str:
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
    w.writerow([_cell(c, delimiter) for c in columns])
    w.writerows([_cell(row.get(c), delimiter) for c in columns] for row in rows)
    # The byte-order mark makes Excel read the file as UTF-8 instead of garbling Cyrillic.
    return "\ufeff" + buf.getvalue()


def _timeline(run_path: Path):
    path = run_path / "timeline.json"
    timeline = scrub(read_json(path, list))
    check_timeline(timeline, str(path))
    segments: dict[str, None] = {}
    rows = []
    for t in timeline:
        row = dict(t)
        by_segment = t.get("segments") if isinstance(t.get("segments"), dict) else {}
        for name, mean in by_segment.items():
            segments[f"mean: {name}"] = None
            row[f"mean: {name}"] = mean
        rows.append(row)
    return (*TIMELINE_COLUMNS, *segments), rows


def _agents(run_path: Path):
    path = run_path / "agents.json"
    rows = []
    for i, a in enumerate(scrub(read_json(path, list))):
        require_keys(a, AGENT_KEYS, f"{path} agent #{i}")
        if not _is_number(a["stance"]) or not _is_number(a["initial_stance"]):
            raise RunDataError(f"{path} agent #{i}: stance and initial_stance must be numbers")
        change = round(a["stance"] - a["initial_stance"], 4)
        rows.append({**a, "change": change})
    return AGENT_COLUMNS, rows


def _posts(run_path: Path):
    path = run_path / "posts.jsonl"
    try:
        # split on "\n" only: a post may contain U+2028, which splitlines() would treat as a line end
        lines = read_text(path).split("\n")
    except UnicodeDecodeError as e:
        raise RunDataError(f"{path} is not UTF-8 text: {e}") from e
    rows = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            post = json.loads(line)
        except (ValueError, RecursionError) as e:
            raise RunDataError(f"{path} line {n} is not valid JSON") from e
        if not isinstance(post, dict):
            raise RunDataError(f"{path} line {n} must be a JSON object")
        rows.append(scrub(post))
    return POST_COLUMNS, rows


SOURCE_FILES = ("timeline.json", "agents.json", "posts.jsonl")


def run_is_sealed(run_path: Path) -> bool:
    """True when any file export reads is an inf512-v1 envelope (the run was written with INF512_MASTER_KEY)."""
    for name in SOURCE_FILES:
        try:
            with open(Path(run_path) / name, "rb") as f:
                head = f.read(4096)
        except OSError:
            continue
        if inf5.has_inf5_header(head):
            return True
    return False


def export_is_private(run_path: Path) -> bool:
    """CSV output is always plaintext; treat it as sensitive when the run is sealed or a master key is set."""
    return run_is_sealed(run_path) or inf5.load_master() is not None


def export_run(run_path: Path, out_dir: Path | None = None, delimiter: str = ",") -> list[Path]:
    """Write the three CSV files into ``out_dir`` (the run folder by default).

    The CSVs are plaintext by design. For an encrypted run (or with INF512_MASTER_KEY set) they are
    created owner-only (0600) so the decrypted copy is not readable by other local users."""
    run_path = Path(run_path)
    private = export_is_private(run_path)
    # Read everything before writing anything: a damaged file must not leave a partial export.
    tables = {"timeline.csv": _timeline(run_path), "agents.csv": _agents(run_path), "posts.csv": _posts(run_path)}
    texts = {name: to_csv(*table, delimiter=delimiter) for name, table in tables.items()}
    out = ensure_dir(Path(out_dir) if out_dir else run_path)
    for name, text in texts.items():
        if private:
            _swap_in(out / name, text, 0o600)
        else:
            write_text_atomic(out / name, text)
    return [out / name for name in texts]
