"""Step 1 — mirror the world: turn seed material into a structured world model."""

from __future__ import annotations

import math

from .config import Scenario, SegmentSpec
from .llm import LLM
from .schemas import Segment, WorldModel, clamp

SYSTEM = (
    "You are the world-modelling analyst inside Zerkalo, a public-opinion simulation engine used "
    "for forecasting and message testing. You read seed material and describe the social world "
    "a simulated public will live in. Be concrete, neutral and evidence-based; do not invent "
    "statistics that the material does not support."
)


def _given_numbers(s: SegmentSpec) -> str:
    given = [f"{k} {getattr(s, k)}" for k in ("baseline_stance", "susceptibility") if k in s.model_fields_set]
    return "".join(f"; {g}" for g in given)


def _prompt(sc: Scenario, seed_text: str) -> str:
    segs = ""
    if sc.segments:
        segs = "\nThe client has defined these audience segments; keep their names and shares:\n" + "\n".join(
            f"- {s.name} (share {s.share}{_given_numbers(s)}): {s.description}" for s in sc.segments
        )
    return f"""Build a world model for this simulation.

Proposition being forecast (+1 = full support, -1 = full opposition):
{sc.proposition}

Context from the client:
{sc.context or "(none)"}

Seed material:
{seed_text or "(none supplied)"}
{segs}

Return:
- summary: 3-5 sentences on the situation as the public currently sees it
- key_facts: the facts most likely to shape opinion
- stakeholders: who has a voice in this debate and where they likely stand
- fault_lines: the disagreements opinion will split along
- segments: 3-6 audience segments; share values sum to 1; baseline_stance in [-1, 1] toward the
  proposition before any campaign; susceptibility in [0, 1] = how easily the segment's view moves."""


async def build_world(sc: Scenario, llm: LLM) -> WorldModel:
    hint = {"proposition": sc.proposition, "segments": [s.model_dump() for s in sc.segments] or None}
    world = await llm.structured(SYSTEM, _prompt(sc, sc.seed_text()), WorldModel, role="analyst", hint=hint)
    return normalise(apply_client_segments(sc, world))


def apply_client_segments(sc: Scenario, world: WorldModel) -> WorldModel:
    """Client-defined segments are binding: the model may rename, re-share or drop them, so
    names and shares come from the scenario, as do baseline_stance/susceptibility when the
    client set them. Otherwise the model's estimate for the same-named segment is kept."""
    if not sc.segments:
        return world
    modelled = {" ".join(m.name.split()).casefold(): m for m in world.segments}
    segs = []
    for s in sc.segments:
        m = modelled.get(" ".join(s.name.split()).casefold())
        pick = lambda k: getattr(s, k) if k in s.model_fields_set or m is None else getattr(m, k)
        segs.append(Segment(
            name=s.name, share=s.share, description=s.description or (m.description if m else ""),
            baseline_stance=pick("baseline_stance"), susceptibility=pick("susceptibility"),
        ))
    world.segments = segs
    return world


def normalise(world: WorldModel) -> WorldModel:
    segs = world.segments or [Segment(name="General public", share=1, description="", baseline_stance=0, susceptibility=0.5)]
    # A non-finite share (NaN/inf from a model) counts as 0 rather than poisoning the total.
    share = lambda s: s.share if math.isfinite(s.share) and s.share > 0 else 0.0
    total = sum(share(s) for s in segs)
    if total <= 0:  # no usable shares at all: split the public evenly
        share, total = (lambda s: 1.0), float(len(segs))
    # Results are keyed by segment name: blank or repeated names would merge segments in the summary.
    names: list[str] = []
    for i, s in enumerate(segs, 1):
        base = " ".join(str(s.name).split()) or f"Segment {i}"
        name, k = base, 2
        while name in names:
            name, k = f"{base} ({k})", k + 1
        names.append(name)
    world.segments = [
        Segment(
            name=name,
            share=share(s) / total,
            description=s.description,
            baseline_stance=clamp(s.baseline_stance),
            susceptibility=clamp(s.susceptibility, 0, 1),
        )
        for s, name in zip(segs, names)
    ]
    return world
