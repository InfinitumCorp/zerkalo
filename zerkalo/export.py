"""A finished run as spreadsheets: timeline.csv, agents.csv and posts.csv (seeds.csv for a run replayed on
several seeds, interviews.csv once anyone in it has been interviewed). A comparison or sweep folder becomes one table, comparison.csv or sweep.csv,
with a row per variant or value."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from .interview import read_log
from .rundata import AGENT_KEYS, RunDataError, check_timeline, ensure_dir, read_json, require_keys, write_text_atomic
from .schemas import scrub

TIMELINE_COLUMNS = ("round", "support", "oppose", "neutral", "mean", "polarization", "exposed", "posts", "reposts")
AGENT_COLUMNS = ("id", "name", "segment", "age", "occupation", "city", "is_llm", "influence", "certainty",
                 "susceptibility", "activity", "initial_stance", "stance", "change")
INTERVIEW_COLUMNS = ("at", "session", "agent", "name", "segment", "stance", "question", "answer", "mock")
POST_COLUMNS = ("id", "round", "author", "author_name", "kind", "stance", "parent", "root", "premise", "likes",
                "reposts", "comments", "text")

COMPARISON_COLUMNS = ("rank", "label", "status", "premise", "support_mean", "support_min", "support_max",
                      "support_delta", "vs_baseline", "wins", "oppose", "exposure", "polarization", "llm_failures",
                      "sharers", "shares", "comments", "likes", "depth")
SWEEP_COLUMNS = ("run", "status", "best", "support_mean", "support_min", "support_max", "vs_baseline", "wins",
                 "seeds", "oppose", "exposure", "sharers", "shares", "depth", "llm_decisions", "llm_failures")
SEED_COLUMNS = ("seed", "final_support", "final_oppose", "support_delta", "mean_stance_delta", "final_polarization",
                "exposure", "tipping_round", "llm_decisions", "llm_failures", "sharers", "shares", "comments", "likes",
                "depth")
SPREAD_KEYS = ("sharers", "shares", "comments", "likes", "depth")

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


def _seeds(run_path: Path):
    """replicates.json (written by --seeds N, the first entry being the run itself): a row per seed with its
    outcome, how the premise spread, and each segment's final mean stance."""
    path = run_path / "replicates.json"
    data = scrub(read_json(path, list))
    segments: dict[str, None] = {}
    rows = []
    for i, r in enumerate(data):
        if not isinstance(r, dict):
            raise RunDataError(f"{path} entry #{i} must be a JSON object")
        row = {**r, "seed": r.get("run_seed")}
        spread = r.get("spread") if isinstance(r.get("spread"), dict) else {}
        row |= {k: spread[k] for k in SPREAD_KEYS if k in spread}
        by_segment = r.get("segments") if isinstance(r.get("segments"), dict) else {}
        for name, seg in by_segment.items():
            segments[f"final: {name}"] = None
            row[f"final: {name}"] = seg.get("final") if isinstance(seg, dict) else None
        rows.append(row)
    return (*SEED_COLUMNS, *segments), rows


def _interviews(run_path: Path, skipped: list[int]):
    """interviews.jsonl is an append-only log that `interview` adds to; a line torn by a crash
    is skipped (its number added to ``skipped``) rather than costing the whole export."""
    rows, bad = read_log(run_path)
    skipped += bad
    return INTERVIEW_COLUMNS, rows


def export_run(run_path: Path, out_dir: Path | None = None, skipped: list[int] | None = None) -> list[Path]:
    """Write the CSV files into ``out_dir`` (the run folder by default). ``skipped`` collects the
    numbers of damaged interviews.jsonl lines that were left out."""
    run_path = Path(run_path)
    # Read everything before writing anything: a damaged file must not leave a partial export.
    tables = {"timeline.csv": _timeline(run_path), "agents.csv": _agents(run_path), "posts.csv": _posts(run_path)}
    if (run_path / "replicates.json").is_file():
        tables["seeds.csv"] = _seeds(run_path)
    if (run_path / "interviews.jsonl").is_file():
        tables["interviews.csv"] = _interviews(run_path, skipped if skipped is not None else [])
    texts = {name: to_csv(*table) for name, table in tables.items()}
    out = ensure_dir(Path(out_dir) if out_dir else run_path)
    for name, text in texts.items():
        write_text_atomic(out / name, text)
    return [out / name for name in texts]


def _rows(data: dict, key: str, path: Path) -> list[dict]:
    rows = data.get(key)
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise RunDataError(f"{path}: {key} must be a list of JSON objects")
    return rows


def _missing(data: dict, path: Path) -> list:
    missing = data.get("missing", [])
    if not isinstance(missing, list):
        raise RunDataError(f"{path}: missing must be a list")
    return missing


def _comparison(folder: Path):
    path = folder / "comparison.json"
    data = scrub(read_json(path, dict))
    segments: dict[str, None] = {}
    rows = []
    for v in _rows(data, "variants", path):
        row = {**v, "status": "finished"}
        spread = v.get("spread") if isinstance(v.get("spread"), dict) else {}
        row |= {k: spread[k] for k in SPREAD_KEYS if k in spread}
        shifts = v.get("segment_shifts") if isinstance(v.get("segment_shifts"), dict) else {}
        for name, shift in shifts.items():
            segments[f"shift: {name}"] = None
            row[f"shift: {name}"] = shift
        rows.append(row)
    rows += [{"label": m, "status": "not finished"} for m in _missing(data, path)]
    return (*COMPARISON_COLUMNS, *segments), rows


def _sweep(folder: Path):
    path = folder / "sweep.json"
    data = scrub(read_json(path, dict))
    param = data.get("param")
    if not isinstance(param, str) or not param:
        raise RunDataError(f"{path}: param must be the name of the setting that was varied")
    best = data.get("best_value")
    rows = [{**p, param: p.get("value"), "status": "finished", "best": "yes" if p.get("value") == best else ""}
            for p in _rows(data, "points", path)]
    rows += [{param: m, "status": "not finished"} for m in _missing(data, path)]
    return (param, *SWEEP_COLUMNS), rows


def summary_kind(folder: Path) -> str | None:
    """"comparison" or "sweep" for a folder that `compare`/`sweep` wrote its table into, else None."""
    folder = Path(folder)
    for kind in ("comparison", "sweep"):
        if (folder / f"{kind}.json").is_file():
            return kind
    return None


def export_summary(folder: Path, out_dir: Path | None = None) -> Path:
    """comparison.csv or sweep.csv for a compare or sweep folder (into ``out_dir``, the folder by default).
    Variants or values a stopped command never finished are rows with status "not finished"."""
    folder = Path(folder)
    kind = summary_kind(folder)
    if kind is None:
        raise FileNotFoundError(2, "no comparison.json or sweep.json", str(folder / "comparison.json"))
    text = to_csv(*(_comparison(folder) if kind == "comparison" else _sweep(folder)))
    out = ensure_dir(Path(out_dir) if out_dir else folder) / f"{kind}.csv"
    write_text_atomic(out, text)
    return out
