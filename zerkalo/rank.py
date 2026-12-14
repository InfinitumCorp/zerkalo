"""`zerkalo rank`: read drafts and their predicted action probabilities from a file and order them.

Offline: the predictions are the file's own, so no model is called and nothing is spent.
The scoring itself is `feed_rank.score_candidates`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .config import ScenarioError, _parse_yaml
from .feed_rank import FOR_YOU_WEIGHTS, score_candidates, weighted_terms
from .schemas import scrub

# Far above any real set of drafts; keeps a wrong file (a data dump) from being read into memory.
MAX_BYTES = 5_000_000
MAX_DRAFTS = 1000
FILE_FIELDS = ("candidates", "weights")
FLAGS = ("in_network", "mutual", "reply", "repost", "vqv_eligible")
DRAFT_FIELDS = ("id", "text", "author", "predictions", *FLAGS)


def _unknown(mapping: dict, known: tuple[str, ...], where: str) -> None:
    """A misspelt field (`prediction:`) would otherwise score the draft as if it predicted nothing."""
    extra = [repr(k) for k in mapping if k not in known]
    if extra:
        raise ValueError(f"{where}: unknown field(s) {', '.join(extra[:5])}; expected {', '.join(known)}")


def _read(path: Path):
    if path.is_dir():
        raise ValueError(f"drafts path is a folder, not a file: {path}")
    with path.open("rb") as f:  # bounded read: the size of a pipe or device is not known up front
        raw = f.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError(f"{path}: larger than {MAX_BYTES:,} bytes")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise ValueError(f"{path}: not UTF-8 text") from e
    if path.suffix.lower() == ".json":  # not through YAML, which refuses tab-indented JSON
        try:
            return json.loads(text)
        except RecursionError as e:
            raise ValueError(f"invalid JSON in {path}: nested too deeply") from e
        except ValueError as e:
            raise ValueError(f"invalid JSON in {path}: {e}") from e
    try:
        return _parse_yaml(text, path)
    except ScenarioError as e:  # the shared safe loader; this is not a scenario file
        raise ValueError(str(e)) from e


def load_drafts(path: str | Path) -> tuple[list[dict], dict]:
    """The drafts and the weights to score them with.

    The file is a list of drafts, or a mapping with `candidates` and optional `weights`.
    Weights in the file override the published ones name by name.
    """
    path = Path(path)
    data = scrub(_read(path))
    if isinstance(data, list):
        data = {"candidates": data}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a list of drafts, or a mapping with 'candidates'")
    _unknown(data, FILE_FIELDS, str(path))
    drafts = data.get("candidates")
    if not isinstance(drafts, list) or not drafts:
        raise ValueError(f"{path}: 'candidates' must be a non-empty list of drafts")
    if len(drafts) > MAX_DRAFTS:
        raise ValueError(f"{path}: more than {MAX_DRAFTS:,} drafts")
    overrides = data.get("weights")
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError(f"{path}: 'weights' must be a mapping of action name to number")
    for name, value in (overrides or {}).items():
        if value is None:  # `reply:` with nothing after it would silently switch the action off
            raise ValueError(f"{path}: weight {name!r} has no value (use 0 to switch an action off)")

    out, seen = [], set()
    for number, draft in enumerate(drafts, 1):
        where = f"{path}: draft {number}"
        if not isinstance(draft, dict):
            raise ValueError(f"{where}: must be a mapping of fields")
        _unknown(draft, DRAFT_FIELDS, where)
        if not isinstance(draft.get("predictions"), dict) or not draft["predictions"]:
            raise ValueError(f"{where}: 'predictions' must map action names to numbers")
        for flag in FLAGS:  # the text "false" is truthy, so only real booleans are taken
            if flag in draft and not isinstance(draft[flag], bool):
                raise ValueError(f"{where}: {flag} must be true or false, got {draft[flag]!r}")
        ident = draft.get("id", number)
        if isinstance(ident, bool) or not isinstance(ident, (str, int)):
            raise ValueError(f"{where}: id must be text or a whole number")
        if str(ident) in seen:
            raise ValueError(f"{where}: id {ident!r} is used twice (a draft with no id gets its position)")
        seen.add(str(ident))
        out.append({**draft, "id": ident})
    return out, {**FOR_YOU_WEIGHTS, **(overrides or {})}


def rank_drafts(drafts: list[dict], weights: dict, *, oon_weight: float = 1.0,
                author_diversity: bool = False) -> list[dict]:
    """Ordered rows with each draft's score and the non-zero contributions behind it."""
    rows = []
    ranked = score_candidates(drafts, weights, oon_weight=oon_weight, author_diversity=author_diversity)
    for place, draft in enumerate(ranked, 1):
        terms = weighted_terms(
            weights, draft["predictions"], in_network=draft.get("in_network", True),
            mutual=draft.get("mutual", False), vqv_eligible=draft.get("vqv_eligible", False),
        )
        # Finite inputs can still overflow when multiplied: an infinite or NaN score has no rank.
        if not all(math.isfinite(v) for v in (draft["score"], draft["weighted"], *(v for _, v in terms))):
            raise ValueError(f"draft {draft['id']!r}: the score overflows; use smaller weights and predictions")
        rows.append({
            "rank": place,
            "id": draft["id"],
            "score": draft["score"],
            "weighted": draft["weighted"],
            "text": str(draft.get("text") or ""),
            "terms": {name: value for name, value in terms if value},
        })
    return rows


def format_ranking(rows: list[dict]) -> str:
    """One line per draft, then what helps and hurts it most."""
    lines = []
    for row in rows:
        text = " ".join(row["text"].split())
        if len(text) > 70:
            text = text[:69] + "…"
        ident = " ".join(str(row["id"]).split())
        lines.append(f"{row['rank']:>3}. {row['score']:10.4f}  {ident}" + (f"  {text}" if text else ""))
        terms = row["terms"]
        why = []
        if terms and max(terms.values()) > 0:
            name = max(terms, key=terms.get)
            why.append(f"helps most: {name} {terms[name]:+.4f}")
        if terms and min(terms.values()) < 0:
            name = min(terms, key=terms.get)
            why.append(f"hurts most: {name} {terms[name]:+.4f}")
        if why:
            lines.append("     " + ", ".join(why))
    return "\n".join(lines)
