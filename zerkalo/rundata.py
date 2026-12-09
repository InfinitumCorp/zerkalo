"""Read the JSON files a finished run wrote, with clear errors when one is damaged."""

from __future__ import annotations

import json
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


def read_json(path: Path, kind: type):
    """Parse one run file. Missing files raise FileNotFoundError; damaged ones raise RunDataError."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunDataError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, kind):
        raise RunDataError(f"{path} must contain a JSON {'object' if kind is dict else 'list'}")
    return data


def require_keys(item, keys: tuple[str, ...], where: str) -> None:
    if not isinstance(item, dict):
        raise RunDataError(f"{where} entry must be a JSON object")
    missing = [k for k in keys if k not in item]
    if missing:
        raise RunDataError(f"{where} is missing: {', '.join(missing)}")
