"""Deterministic provenance and configuration-drift auditor for Zerkalo runs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from .rundata import SUMMARY_KEYS


class ConfigDrift(BaseModel):
    """Represents a specific difference between two configurations."""
    path: str
    left: Any
    right: Any


class AuditResult(BaseModel):
    """The final report of a run comparison."""
    model_config = ConfigDict(frozen=True)

    reproducible: bool
    left_hash: str
    right_hash: str
    drifts: list[ConfigDrift]
    metric_deltas: dict[str, float]
    summary: str


def canonical_hash(payload: Any) -> str:
    """SHA-256 hash of a canonical, sorted JSON representation."""
    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _find_drifts(left: Any, right: Any, path: str = "") -> list[ConfigDrift]:
    """Recursively find differences between two data structures."""
    drifts = []
    if type(left) is not type(right):
        drifts.append(ConfigDrift(path=path, left=left, right=right))
        return drifts

    if isinstance(left, dict):
        keys = sorted(set(left.keys()) | set(right.keys()))
        for k in keys:
            new_path = f"{path}.{k}" if path else k
            if k not in left or k not in right:
                drifts.append(ConfigDrift(path=new_path, left=left.get(k), right=right.get(k)))
            else:
                drifts.extend(_find_drifts(left[k], right[k], new_path))
    elif isinstance(left, list):
        if len(left) != len(right):
            drifts.append(ConfigDrift(path=path, left=f"len={len(left)}", right=f"len={len(right)}"))
        else:
            for i, (l_item, r_item) in enumerate(zip(left, right)):
                drifts.extend(_find_drifts(l_item, r_item, f"{path}[{i}]"))
    else:
        if isinstance(left, (float, int)) and isinstance(right, (float, int)):
            if not math.isclose(float(left), float(right), rel_tol=1e-9):
                drifts.append(ConfigDrift(path=path, left=left, right=right))
        elif left != right:
            drifts.append(ConfigDrift(path=path, left=left, right=right))
    
    return drifts


def audit_runs(left_dir: Path, right_dir: Path, tolerance: float = 1e-6) -> AuditResult:
    """Compare two run directories for reproducibility and drift."""
    def load_summary(d: Path) -> dict[str, Any]:
        p = d / "summary.json"
        if not p.exists():
            return {}
        return json.loads(p.read_text(encoding="utf-8"))

    left_data = load_summary(left_dir)
    right_data = load_summary(right_dir)

    left_h = canonical_hash(left_data)
    right_h = canonical_hash(right_data)

    drifts = _find_drifts(left_data, right_data)
    
    metric_deltas = {}
    for key in SUMMARY_KEYS:
        l_val = left_data.get(key)
        r_val = right_data.get(key)
        if isinstance(l_val, (int, float)) and isinstance(r_val, (int, float)):
            delta = float(r_val) - float(l_val)
            if abs(delta) > tolerance:
                metric_deltas[key] = delta

    reproducible = (left_h == right_h) or (not drifts and not metric_deltas)
    
    status = "VERIFIED" if reproducible else "DRIFT DETECTED"
    summary_text = f"Audit {status}: {len(drifts)} structural drifts, {len(metric_deltas)} metric deltas."

    return AuditResult(
        reproducible=reproducible,
        left_hash=left_h,
        right_hash=right_h,
        drifts=drifts,
        metric_deltas=metric_deltas,
        summary=summary_text
    )


def render_audit_markdown(result: AuditResult) -> str:
    """Render the audit result as a monochrome Markdown report."""
    lines = [
        "# Zerkalo Audit Report",
        "",
        f"**Status:** {'PASSED' if result.reproducible else 'FAILED'}",
        f"**Summary:** {result.summary}",
        "",
        "## Provenance",
        f"- Left Hash:  `{result.left_hash}`",
        f"- Right Hash: `{result.right_hash}`",
        ""
    ]

    if result.drifts:
        lines.extend([
            "## Structural Drifts",
            "| Path | Left | Right |",
            "| :--- | :--- | :--- |"
        ])
        for d in result.drifts:
            lines.append(f"| {d.path} | {d.left} | {d.right} |")
        lines.append("")

    if result.metric_deltas:
        lines.extend([
            "## Metric Deltas",
            "| Metric | Delta |",
            "| :--- | :--- |"
        ])
        for k, v in result.metric_deltas.items():
            lines.append(f"| {k} | {v:+.6f} |")
        lines.append("")

    return "\n".join(lines)
