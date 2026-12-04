"""Tunable parameters of the Zerkalo opinion model.

Zerkalo has no trained weights; its "prediction model" is the simulation. These are the knobs
that shape its forecasts. Defaults are the values fitted by ``zerkalo calibrate --fit`` against
the synthetic backtest suite (see docs/TUNING.md); every field is range-validated.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Tuning(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # bounded-confidence crowd model
    confidence_base: float = Field(0.2688, ge=0.05, le=1.5, description="base confidence bound (eps)")
    confidence_uncertainty: float = Field(0.9, ge=0.0, le=2.0, description="extra bound per unit of (1 - certainty)")
    learn_rate: float = Field(0.3, ge=0.0, le=1.0, description="convergence rate toward the feed mean")
    certainty_damping: float = Field(0.3438, ge=0.0, le=1.0, description="how much certainty slows updating")
    susceptibility_scale: float = Field(0.625, ge=0.0, le=3.0, description="multiplier on segment susceptibility")
    backfire: float = Field(0.04, ge=0.0, le=0.3, description="push away from views beyond the bound")
    noise: float = Field(0.01, ge=0.005, le=0.2, description="per-decision stance noise (stddev)")
    # feed / exposure
    premise_weight: float = Field(3.25, ge=0.0, le=10.0, description="extra feed weight of the premise post")
    engagement_weight: float = Field(0.0375, ge=0.0, le=2.0, description="feed weight per engagement point")
    activity_scale: float = Field(1.3625, ge=0.1, le=3.0, description="multiplier on the share of agents online per round")
    # premise strength mapping (mock persuasiveness of a premise text: floor + span * u)
    strength_floor: float = Field(0.375, ge=0.0, le=1.0)
    strength_span: float = Field(0.6625, ge=0.0, le=1.0)
    # graph
    homophily: float = Field(0.75, ge=0.0, le=1.0, description="share of follows inside the own segment")
    follows: int = Field(8, ge=2, le=40, description="mean accounts followed")
    # LLM-agent vs crowd blending: 0 = pure LLM decision, 1 = pure rule model
    llm_blend: float = Field(0.0, ge=0.0, le=1.0)
    # mock LLM agent response
    mock_pull: float = Field(0.35, ge=0.0, le=1.0, description="mock agent pull toward the feed")
    mock_premise_pull: float = Field(0.125, ge=0.0, le=1.0, description="mock agent pull toward the premise")


DEFAULT = Tuning()
