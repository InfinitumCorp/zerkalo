"""Scenario configuration (loaded from YAML)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class Premise(BaseModel):
    """The message under test, released into the synthetic public."""

    label: str = "A"
    source: str = "Owned outlet"
    text: str
    stance: float = Field(0.8, description="Direction the premise pushes: -1 oppose … +1 support")
    reach: float = Field(0.15, description="Share of the public that follows the source at injection")
    inject_round: int = Field(2, ge=1)

    @field_validator("stance")
    @classmethod
    def _clamp_stance(cls, v: float) -> float:
        return max(-1.0, min(1.0, v))

    @field_validator("reach")
    @classmethod
    def _clamp_reach(cls, v: float) -> float:
        return max(0.0, min(1.0, v))


class SegmentSpec(BaseModel):
    name: str
    share: float = Field(..., ge=0.0)
    description: str = ""
    baseline_stance: float = 0.0
    susceptibility: float = 0.5


class Models(BaseModel):
    agent: str = "claude-opus-5-5"
    analyst: str = "claude-opus-5-5"
    agent_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    analyst_effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    concurrency: int = Field(8, ge=1)


class Scenario(BaseModel):
    name: str
    proposition: str = Field(..., description="The outcome being forecast, phrased so +1 = support")
    goal: Literal["increase", "decrease"] = "increase"
    context: str = ""
    seed_files: list[str] = []
    segments: list[SegmentSpec] = []
    premise: Premise | None = None
    variants: list[Premise] = []
    n_agents: int = Field(300, ge=1)
    n_llm_agents: int = Field(24, ge=0)
    rounds: int = Field(10, ge=1)
    active_fraction: float = Field(0.35, ge=0.0, le=1.0)
    language: str = "English"
    random_seed: int = 7
    models: Models = Models()

    base_dir: Path = Path(".")

    @model_validator(mode="after")
    def _segments_have_share(self) -> "Scenario":
        if self.segments and sum(sg.share for sg in self.segments) <= 0:
            raise ValueError("segment shares must sum to a positive number")
        return self

    @model_validator(mode="after")
    def _unique_premise_labels(self) -> "Scenario":
        # Each premise label becomes a run folder in `compare`; duplicates would silently overwrite each other.
        seen: set[str] = {"baseline"}
        for p in self.all_premises():
            key = p.label.casefold()
            if key in seen:
                raise ValueError(f"duplicate or reserved premise label: {p.label!r} (labels must be unique, and not 'baseline')")
            seen.add(key)
        return self

    @model_validator(mode="after")
    def _premises_land_in_run(self) -> "Scenario":
        # A premise injected after the last round never reaches anyone: the variant would silently equal baseline.
        for p in self.all_premises():
            if p.inject_round > self.rounds:
                raise ValueError(f"premise {p.label!r} inject_round {p.inject_round} is after the last round ({self.rounds})")
        return self

    def with_rounds(self, rounds: int) -> "Scenario":
        """Copy with a different round count, re-validated (premises must still land inside the run)."""
        sc = Scenario.model_validate({**self.model_dump(exclude={"base_dir"}), "rounds": rounds})
        sc.base_dir = self.base_dir
        return sc

    def seed_text(self) -> str:
        root = self.base_dir.resolve()
        parts = []
        for f in self.seed_files:
            p = (root / f).resolve()
            if not p.is_relative_to(root):
                raise ValueError(f"seed file escapes the scenario directory: {f}")
            parts.append(f"### {p.name}\n{p.read_text(encoding='utf-8')}")
        return "\n\n".join(parts)

    def all_premises(self) -> list[Premise]:
        out = list(self.variants)
        if self.premise and all(v.text != self.premise.text for v in out):
            out.insert(0, self.premise)
        return out


def load_scenario(path: str | Path) -> Scenario:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"scenario file {path} must contain a YAML mapping")
    sc = Scenario(**data)
    sc.base_dir = path.parent
    return sc
