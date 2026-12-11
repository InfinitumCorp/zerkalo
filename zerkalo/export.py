"""A finished run as spreadsheets: timeline.csv, agents.csv and posts.csv (and interviews.csv once anyone
in it has been interviewed)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from .rundata import AGENT_KEYS, RunDataError, check_timeline, ensure_dir, read_json, require_keys, write_text_atomic
from .schemas import scrub

TIMELINE_COLUMNS = ("round", "support", "oppose", "neutral", "mean", "polarization", "exposed", "posts", "reposts")
AGENT_COLUMNS = ("id", "name", "segment", "age", "occupation", "city", "is_llm", "influence", "certainty",
                 "susceptibility", "activity", "initial_stance", "stance", "change")
INTERVIEW_COLUMNS = ("at", "session", "agent", "name", "segment", "stance", "question", "answer", "mock")
POST_COLUMNS = ("id", "round", "author", "author_name", "kind", "stance", "parent", "root", "premise", "likes",
                "reposts", "comments", "text")

# Excel and friends run a cell that starts like this as a formula, and names and posts are written by a model.
_FORMULA = ("=", "+", "-", "@", "\t", "\r")


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        v = json.dumps(v, ensure_ascii=False)
    if isinstance(v, str) and v.startswith(_FORMULA):
        return "'" + v
    return v


def to_csv(columns, rows) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([_cell(c) for c in columns])
    w.writerows([_cell(row.get(c)) for c in columns] for row in rows)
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
        try:
            change = round(a["stance"] - a["initial_stance"], 4)
        except TypeError:
            raise RunDataError(f"{path} agent #{i}: stance and initial_stance must be numbers") from None
        rows.append({**a, "change": change})
    return AGENT_COLUMNS, rows


def _posts(run_path: Path):
    path = run_path / "posts.jsonl"
    try:
        # split on "\n" only: a post may contain U+2028, which splitlines() would treat as a line end
        lines = path.read_text(encoding="utf-8-sig").split("\n")
    except UnicodeDecodeError as e:
        raise RunDataError(f"{path} is not UTF-8 text: {e}") from e
    rows = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            post = json.loads(line)
        except (json.JSONDecodeError, RecursionError) as e:
            raise RunDataError(f"{path} line {n} is not valid JSON") from e
        if not isinstance(post, dict):
            raise RunDataError(f"{path} line {n} must be a JSON object")
        rows.append(scrub(post))
    return POST_COLUMNS, rows


def _interviews(run_path: Path, skipped: list[int]):
    """interviews.jsonl is an append-only log that `interview` adds to; a line torn by a crash
    is skipped (its number added to ``skipped``) rather than costing the whole export."""
    path = run_path / "interviews.jsonl"
    try:
        lines = path.read_text(encoding="utf-8-sig", errors="replace").split("\n")
    except OSError as e:
        raise RunDataError(f"{path} cannot be read: {e.strerror or e}") from e
    rows = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            row = None
        if isinstance(row, dict):
            rows.append(scrub(row))
        else:
            skipped.append(n)
    return INTERVIEW_COLUMNS, rows


def export_run(run_path: Path, out_dir: Path | None = None, skipped: list[int] | None = None) -> list[Path]:
    """Write the CSV files into ``out_dir`` (the run folder by default). ``skipped`` collects the
    numbers of damaged interviews.jsonl lines that were left out."""
    run_path = Path(run_path)
    # Read everything before writing anything: a damaged file must not leave a partial export.
    tables = {"timeline.csv": _timeline(run_path), "agents.csv": _agents(run_path), "posts.csv": _posts(run_path)}
    if (run_path / "interviews.jsonl").is_file():
        tables["interviews.csv"] = _interviews(run_path, skipped if skipped is not None else [])
    texts = {name: to_csv(*table) for name, table in tables.items()}
    out = ensure_dir(Path(out_dir) if out_dir else run_path)
    for name, text in texts.items():
        write_text_atomic(out / name, text)
    return [out / name for name in texts]
