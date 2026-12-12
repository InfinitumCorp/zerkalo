"""Structured-output schemas exchanged with the LLM.

Kept to plain types so they translate cleanly to JSON Schema for structured outputs;
numeric ranges are enforced in code (see ``clamp``), not in the schema.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, model_validator

_SURROGATE = re.compile(r"[\ud800-\udfff]")


def scrub(v: Any) -> Any:
    """Replace lone UTF-16 surrogates (a JSON "\\ud83d" escape decodes to one) in every string and dict key.
    They cannot be encoded as UTF-8, so they would crash the next prompt or the saved run files."""
    if isinstance(v, str):
        return _SURROGATE.sub("\ufffd", v)
    if isinstance(v, list):
        return [scrub(x) for x in v]
    if isinstance(v, dict):
        return {scrub(k): scrub(x) for k, x in v.items()}  # keys too: segment names key summary.json
    return v


class _ModelOutput(BaseModel):
    """Base for everything parsed from model output: strings are scrubbed before validation."""

    @model_validator(mode="before")
    @classmethod
    def _scrub(cls, data: Any) -> Any:
        return scrub(data)


def clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    """Clamp into [lo, hi]. NaN (a model can emit it; JSON parsers accept it) maps to the
    midpoint instead of silently becoming ``hi`` the way ``min``/``max`` would make it."""
    x = float(x)
    if math.isnan(x):
        return (lo + hi) / 2
    return max(lo, min(hi, x))


def _listify(data: Any, keys: tuple[str, ...]) -> Any:
    """A list-of-text field given as null or as one string becomes [] / [string]; inside a list a null
    item is dropped and a bare number becomes its text (one such item failed the whole object).
    Other types are left to fail."""
    if not isinstance(data, dict):
        return data
    data = dict(data)
    for k in keys:
        if k in data and data[k] is None:
            data[k] = []
        elif isinstance(data.get(k), str):
            data[k] = [data[k]]
        elif isinstance(data.get(k), list):
            data[k] = [_textnum(x) for x in data[k] if x is not None]
    return data


def _textnum(v: Any) -> Any:
    """A bare finite number becomes its text; anything else (booleans included) is returned unchanged."""
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
        return str(v)
    return v


_AGE = re.compile(r"\s*(\d{1,3}(?:\.\d+)?)\s*(?:y|yo|yrs?|years?(?:\s+old)?)?\.?\s*", re.IGNORECASE)
_PERCENT = re.compile(r"\s*([-+]?\d+(?:\.\d+)?)\s*%\s*")


def _percents(data: dict, keys: tuple[str, ...]) -> None:
    """In place: a number written as a percent string ("60%", "-20 %") becomes a fraction; other text is left to fail."""
    for key in keys:
        v = data.get(key)
        if isinstance(v, str):
            m = _PERCENT.fullmatch(v)
            if m:
                data[key] = float(m.group(1)) / 100


def _unknown(data: dict, keys: tuple[str, ...]) -> None:
    """In place: a number given as null (the model does not know it) becomes NaN, which every caller
    already reads as "unknown" (clamp's midpoint, a share of 0, the agent's current view) instead of
    failing the whole object over one field. A boolean is refused: pydantic would read ``true`` as 1.0,
    a full swing in favour made up from a yes/no."""
    for key in keys:
        if key in data and data[key] is None:
            data[key] = math.nan
        elif isinstance(data.get(key), bool):
            raise ValueError(f"{key} must be a number, not {str(data[key]).lower()}")


def _numtext(data: dict, keys: tuple[str, ...]) -> None:
    """In place: a text field given as a bare number becomes its text; booleans and other types are left to fail."""
    for key in keys:
        if key in data:
            data[key] = _textnum(data[key])


class Stakeholder(_ModelOutput):
    name: str
    role: str
    likely_position: str

    @model_validator(mode="before")
    @classmethod
    def _lenient(cls, data: Any) -> Any:
        """A stakeholder with an unknown (null) role or position failed the whole world model."""
        if isinstance(data, dict):
            data = {**data, **{k: "" for k in ("role", "likely_position") if k in data and data[k] is None}}
            _numtext(data, ("name",))  # a stakeholder named 2024 (a year, a law number)
        return data


class Segment(_ModelOutput):
    name: str
    share: float
    description: str
    baseline_stance: float
    susceptibility: float

    @model_validator(mode="before")
    @classmethod
    def _lenient(cls, data: Any) -> Any:
        """A share (or susceptibility / baseline stance) written "35%" or a null description failed
        the whole world model. A percent string becomes a fraction; normalise() rescales shares anyway. Garbage is still refused."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        _percents(data, ("share", "baseline_stance", "susceptibility"))
        _unknown(data, ("share", "baseline_stance", "susceptibility"))  # normalise: share 0, stance 0, susceptibility 0.5
        _numtext(data, ("name",))  # a segment named 18 (an age band) failed the whole world model
        if "description" in data and data["description"] is None:
            data["description"] = ""
        return data


class WorldModel(_ModelOutput):
    summary: str
    key_facts: list[str]
    stakeholders: list[Stakeholder]
    fault_lines: list[str]
    segments: list[Segment]

    @model_validator(mode="before")
    @classmethod
    def _lenient(cls, data: Any) -> Any:
        """key_facts / fault_lines given as one string or null, a null summary or a null stakeholders
        list failed the whole world model (the run stopped before the first round)."""
        if isinstance(data, dict):
            data = dict(data)
            if "summary" in data and data["summary"] is None:
                data["summary"] = ""
            if "stakeholders" in data and data["stakeholders"] is None:
                data["stakeholders"] = []
        return _listify(data, ("key_facts", "fault_lines"))


class PersonaDraft(_ModelOutput):
    name: str
    age: int
    occupation: str
    city: str
    bio: str
    values: list[str]
    media_diet: list[str]
    stance: float
    certainty: float
    voice: str

    @model_validator(mode="before")
    @classmethod
    def _lenient(cls, data: Any) -> Any:
        """One persona with age 34.5, or values given as a single string / null, failed its whole
        batch of ten (the crowd then replaced all of them). Out-of-range ages are handled by the caller."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        age = data.get("age")
        if isinstance(age, float) and math.isfinite(age):
            data["age"] = round(age)
        elif isinstance(age, str) and (m := _AGE.fullmatch(age)):
            data["age"] = round(float(m.group(1)))  # "34 years", "34.5", "41 y.o"-style slips; words still refused
        elif age is None and "age" in data:
            data["age"] = 0  # unknown age: the caller replaces any age outside 16-110 with a plausible one
        _percents(data, ("stance", "certainty"))  # "60%" failed the batch too
        _unknown(data, ("stance", "certainty"))  # the caller puts an unknown stance at the segment's baseline
        # An unknown (null) city/bio/etc. failed the batch too; the caller fills an empty name and voice.
        for k in ("name", "occupation", "city", "bio", "voice"):
            if k in data and data[k] is None:
                data[k] = ""
        _numtext(data, ("name", "occupation", "city", "bio", "voice"))  # a city or occupation given as a number
        return _listify(data, ("values", "media_diet"))


class PersonaBatch(_ModelOutput):
    personas: list[PersonaDraft]


class AgentAction(_ModelOutput):
    action: Literal["post", "repost", "comment", "like", "ignore"]
    target_post_id: int | None
    text: str | None
    new_stance: float
    reasoning: str

    @model_validator(mode="before")
    @classmethod
    def _lenient(cls, data: Any) -> Any:
        """Accept the small slips JSON-mode models make, which otherwise failed the whole decision:
        "Like" / " post." for the action, the feed's own "[3]" notation (or "", "null") for the
        target, and a null reasoning (``Simulation._sanitise`` already treats it as empty).
        A boolean target is refused."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        act = data.get("action")
        if isinstance(act, str):
            data["action"] = act.strip().strip(".!").lower()
        tgt = data.get("target_post_id")
        if isinstance(tgt, bool):
            # pydantic reads true/false as post 1/post 0: a like or repost of a post the model never named
            raise ValueError(f"target_post_id must be a post id or null, not {str(tgt).lower()}")
        if isinstance(tgt, str):
            t = tgt.strip().strip("[]#").strip()
            data["target_post_id"] = None if t.lower() in ("", "null", "none") else t
        if "reasoning" in data and data["reasoning"] is None:
            data["reasoning"] = ""
        # A "like" without a "text" key, or a "post" without a target, is complete: fill the keys here
        # (not as field defaults) so the JSON schema still asks the model for every field.
        for k in ("target_post_id", "text"):
            data.setdefault(k, None)
        data.setdefault("reasoning", "")
        if isinstance(data.get("text"), (int, float)) and not isinstance(data["text"], bool):
            data["text"] = str(data["text"])
        _percents(data, ("new_stance",))
        _unknown(data, ("new_stance",))  # "no change": Simulation._apply keeps the current view for a non-finite stance
        return data


class ForecastReport(_ModelOutput):
    headline: str
    predicted_outcome: str
    confidence: Literal["low", "medium", "high"]
    key_drivers: list[str]
    resistant_groups: list[str]
    tipping_points: list[str]
    risks: list[str]
    recommended_adjustments: list[str]
    narrative: str

    @model_validator(mode="before")
    @classmethod
    def _lenient(cls, data: Any) -> Any:
        """A confidence of "Medium" / "High." from a JSON-mode model failed the whole analyst report over one word."""
        if isinstance(data, dict) and isinstance(data.get("confidence"), str):
            conf = data["confidence"].strip().strip(".!").lower()
            data = {**data, "confidence": "medium" if conf == "moderate" else conf}  # "moderate" is the common synonym
        if isinstance(data, dict):  # a null headline/outcome/narrative failed the whole report too
            data = {**data, **{k: "" for k in ("headline", "predicted_outcome", "narrative") if k in data and data[k] is None}}
        # A list section given as one string or null failed the report the same way.
        return _listify(data, ("key_drivers", "resistant_groups", "tipping_points", "risks", "recommended_adjustments"))
