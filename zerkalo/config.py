"""Scenario configuration (loaded from YAML)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, field_validator, model_validator

from .schemas import scrub
from .terminal import emit, printable


class ScenarioError(ValueError):
    """A scenario file that is missing, malformed, or fails schema validation."""


def _not_blank(v: str) -> str:
    # Whitespace-only text runs (and bills) a whole simulation about nothing.
    if not v.strip():
        raise ValueError("must not be blank")
    return v


def _not_bool(v):
    # YAML reads yes/no/true/false/on/off as booleans and pydantic would quietly take them as
    # 1/0 (n_agents: true → a one-person public); a number field wants a number.
    if isinstance(v, bool):
        raise ValueError("must be a number, not true/false (yes/no/on/off are booleans in YAML)")
    return v


def segment_key(name: str) -> str:
    """How segment names are matched: case and spacing don't matter."""
    return " ".join(str(name).split()).casefold()


class Premise(BaseModel):
    """The message under test, released into the synthetic public."""

    # YAML accepts .nan/.inf; NaN would slip through the clamps below as 1.0 (min/max quirk).
    model_config = ConfigDict(allow_inf_nan=False)

    label: str = "A"
    source: str = "Owned outlet"
    text: str
    stance: float = Field(0.8, description="Direction the premise pushes: -1 oppose … +1 support")
    reach: float = Field(0.15, description="Share of the public that follows the source at injection")
    inject_round: int = Field(2, ge=1)
    audience: list[str] = Field(
        default_factory=list,
        description="Segments the source is aimed at; `reach` is then a share of them. Empty: the whole public.",
    )

    @field_validator("audience", mode="before")
    @classmethod
    def _one_or_many(cls, v):
        return [] if v is None else [v] if isinstance(v, str) else v

    _text = field_validator("text")(_not_blank)
    _nums = field_validator("stance", "reach", "inject_round", mode="before")(_not_bool)

    @field_validator("stance")
    @classmethod
    def _clamp_stance(cls, v: float) -> float:
        return max(-1.0, min(1.0, v))

    @field_validator("reach")
    @classmethod
    def _clamp_reach(cls, v: float) -> float:
        return max(0.0, min(1.0, v))


class SegmentSpec(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    name: str
    share: float = Field(..., ge=0)  # a negative share is a typo; normalise() would silently zero it
    description: str = ""
    baseline_stance: float = 0.0
    susceptibility: float = 0.5

    _nums = field_validator("share", "baseline_stance", "susceptibility", mode="before")(_not_bool)


class Models(BaseModel):
    agent: str = "claude-opus-5-5"
    analyst: str = "claude-opus-5-5"
    agent_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    analyst_effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    # 0 would build an asyncio.Semaphore(0) that nothing can ever acquire: the run hangs.
    concurrency: int = Field(8, ge=1)

    _nums = field_validator("concurrency", mode="before")(_not_bool)

    @field_validator("agent", "analyst")
    @classmethod
    def _model_id(cls, v: str) -> str:
        # A blank id only fails at the API, where every agent call quietly drops to the rule model.
        v = v.strip()
        if not v:
            raise ValueError("model id must not be blank")
        return v


# Seed material goes into a single analyst prompt. ~1 MB of text is already far past
# what that prompt can usefully hold; anything bigger is almost always a wrong path
# (a video, a database dump) and would be read into memory and billed before failing.
MAX_SEED_BYTES = 1_000_000


# Upper bounds catch typos (rounds: 10000 for 10) before they become a run of millions of paid
# model calls or a public that exhausts memory; far above anything a forecast needs.
MAX_ROUNDS = 1000
MAX_AGENTS = 1_000_000
MAX_LLM_AGENTS = 5000


def _from_file(info: ValidationInfo) -> bool:
    """True when `load_scenario` is validating: the CLI then reports premise problems per command."""
    return bool((info.context or {}).get("from_file"))


class Scenario(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    name: str
    proposition: str = Field(..., description="The outcome being forecast, phrased so +1 = support")
    goal: Literal["increase", "decrease"] = "increase"
    context: str = ""
    seed_files: list[str] = []
    segments: list[SegmentSpec] = []
    premise: Premise | None = None
    variants: list[Premise] = []
    # Bounds keep degenerate values from crashing later (empty public, empty rounds)
    # or hanging (concurrency 0); the CLI flags share these limits via load_scenario.
    n_agents: int = Field(300, ge=1, le=MAX_AGENTS)
    n_llm_agents: int = Field(24, ge=0, le=MAX_LLM_AGENTS)
    rounds: int = Field(10, ge=1, le=MAX_ROUNDS)
    active_fraction: float = Field(0.35, ge=0.0, le=1.0)
    language: str = "English"
    random_seed: int = 7
    models: Models = Models()
    geo_routing: bool = Field(
        False,
        description="Annotate this scenario with cyber geo-routing lookups. Omit to use the saved switch. Default off.",
    )

    base_dir: Path = Path(".")

    _nums = field_validator(
        "n_agents", "n_llm_agents", "rounds", "active_fraction", "random_seed", mode="before"
    )(_not_bool)

    _proposition = field_validator("proposition")(_not_blank)

    @model_validator(mode="after")
    def _known_audiences(self):
        # Only client-defined segments have names known before the (paid) world model is built.
        known = {segment_key(s.name) for s in self.segments}
        for p in [*([self.premise] if self.premise else []), *self.variants]:
            if p.audience and not known:
                raise ValueError(f"premise {p.label!r} has an audience, so the scenario must list its `segments`")
            if unknown := [a for a in p.audience if segment_key(a) not in known]:
                raise ValueError(f"premise {p.label!r}: audience {', '.join(map(repr, unknown))} is not one of "
                                 f"the segments ({', '.join(s.name for s in self.segments)})")
        return self

    @model_validator(mode="after")
    def _segments_have_share(self) -> "Scenario":
        if self.segments and sum(sg.share for sg in self.segments) <= 0:
            raise ValueError("segment shares must sum to a positive number")
        return self

    @model_validator(mode="after")
    def _unique_premise_labels(self, info: ValidationInfo) -> "Scenario":
        # Each premise label becomes a run folder in `compare`; duplicates would silently overwrite each other.
        # A scenario file is still loaded for `run` (`compare` and `check` refuse its labels themselves).
        if _from_file(info):
            return self
        seen: set[str] = {"baseline"}
        for p in self.all_premises():
            key = p.label.casefold()
            if key in seen:
                raise ValueError(f"duplicate or reserved premise label: {p.label!r} (labels must be unique, and not 'baseline')")
            seen.add(key)
        return self

    @model_validator(mode="after")
    def _premises_land_in_run(self, info: ValidationInfo) -> "Scenario":
        # A premise injected after the last round never reaches anyone: the variant would silently equal baseline.
        # A scenario *file* is still loaded (the CLI warns about it, and `--rounds` may extend the run).
        if _from_file(info):
            return self
        for p in self.all_premises():
            if p.inject_round > self.rounds:
                raise ValueError(f"premise {p.label!r} inject_round {p.inject_round} is after the last round ({self.rounds})")
        return self

    def with_rounds(self, rounds: int) -> "Scenario":
        """Copy with a different round count, re-validated (premises must still land inside the run)."""
        # exclude_unset keeps "geo_routing omitted" meaning "use the saved switch".
        sc = Scenario.model_validate({**self.model_dump(exclude={"base_dir"}, exclude_unset=True), "rounds": rounds})
        sc.base_dir = self.base_dir
        return sc

    def seed_text(self) -> str:
        root = self.base_dir.resolve()
        parts = []
        total = 0
        for f in self.seed_files:
            p = (root / f).resolve()
            if not p.is_relative_to(root):
                raise ScenarioError(f"seed file escapes the scenario directory: {f}")
            if not str(f).strip():
                raise ScenarioError("seed_files has an empty entry; list file names only")
            if p.is_dir():
                # Windows reports reading a folder as "Permission denied", which sends people
                # chasing file permissions instead of the path.
                raise ScenarioError(f"seed file is a folder, not a file: {f}; list the files inside it instead")
            try:
                total += p.stat().st_size
                if total > MAX_SEED_BYTES:
                    raise ScenarioError(
                        f"seed material is too large (over {MAX_SEED_BYTES // 1_000_000} MB in total, at {f}); "
                        "trim it to the passages that matter or split it across scenarios")
                text = p.read_text(encoding="utf-8-sig")  # a Notepad BOM is not seed material
            except OSError as e:
                raise ScenarioError(f"seed file not readable: {f}: {e.strerror or e}") from e
            except UnicodeDecodeError as e:
                raise ScenarioError(f"seed file is not UTF-8 text: {f}") from e
            parts.append(f"### {p.name}\n{text}")
        return "\n\n".join(parts)

    def all_premises(self) -> list[Premise]:
        out = list(self.variants)
        # The premise is skipped only when a variant repeats it exactly. Matching on text alone
        # silently dropped it from an A/B of one message at a different reach or source.
        if self.premise and all(v.model_dump() != self.premise.model_dump() for v in out):
            out.insert(0, self.premise)
        return out


def _unknown_keys(data: dict) -> list[tuple[str, list[str]]]:
    """Field names pydantic would silently drop (a typo like `round:` for `rounds:`)."""
    def extra(model: type[BaseModel], item, skip: tuple[str, ...] = ()) -> list[str]:
        if not isinstance(item, dict):
            return []
        return sorted(str(k) for k in item if k not in model.model_fields or k in skip)

    found = [("scenario", extra(Scenario, data, ("base_dir",))),
             ("premise", extra(Premise, data.get("premise"))),
             ("models", extra(Models, data.get("models")))]
    for key, model in (("variants", Premise), ("segments", SegmentSpec)):
        items = data.get(key)
        for i, item in enumerate(items if isinstance(items, list) else []):
            found.append((f"{key}[{i}]", extra(model, item)))
    return [(w, u) for w, u in found if u]


def load_scenario(path: str | Path) -> Scenario:
    path = Path(path)
    if path.is_dir():  # Windows reports a folder as "Permission denied", which sends people the wrong way
        raise ScenarioError(f"scenario path is a folder, not a YAML file: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ScenarioError(f"scenario not readable: {path}: {e.strerror or e}") from e
    except UnicodeDecodeError as e:
        raise ScenarioError(f"scenario is not UTF-8 text: {path}") from e
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as e:
        raise ScenarioError(f"invalid YAML in {path}: {e}") from e
    except ValueError as e:  # an impossible date, or an integer past Python's digit limit
        raise ScenarioError(f"invalid value in {path}: {e}") from e
    if data is None:
        raise ScenarioError(f"scenario file is empty: {path}")
    if not isinstance(data, dict):
        raise ScenarioError(f"scenario must be a YAML mapping of fields, got: {type(data).__name__}")
    bad = [k for k in data if not isinstance(k, str)]
    if bad:  # `1: x` or `yes: …` loads as a non-string key; Scenario(**data) would raise a bare TypeError
        raise ScenarioError(f"scenario field names must be text, got: {', '.join(repr(k) for k in bad)}")
    # A YAML "\ud83d" escape loads as a lone surrogate, which cannot be encoded: it crashed the
    # first prompt or, in a premise label, the save after every paid round.
    data = scrub(data)
    for where, unknown in _unknown_keys(data):
        # The names come from the file, which may be someone else's: no escape sequences on screen.
        emit(printable(f"warning: {path}: unknown {where} field(s) ignored: {', '.join(unknown)}"), file=sys.stderr)
    try:
        sc = Scenario.model_validate(data, context={"from_file": True})
    except ValidationError as e:
        # One readable line per problem ("models.agent: model id must not be blank"), not
        # pydantic's raw error dicts with their internal ctx objects and docs URLs.
        lines = []
        for err in e.errors():
            where = ".".join(str(x) for x in err.get("loc", ())) or "scenario"
            msg = str(err.get("msg", "invalid")).removeprefix("Value error, ")
            lines.append(f"  {where}: {msg}")
        raise ScenarioError("scenario is missing/invalid fields:\n" + "\n".join(lines)) from e
    sc.base_dir = path.parent
    return sc
