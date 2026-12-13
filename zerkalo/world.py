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


# Prompt-only limit on a client segment description. The scenario keeps the full text.
MAX_PROMPT_DESC = 600


def _prompt(sc: Scenario, seed_text: str) -> str:
    segs = ""
    if sc.segments:
        # One line per segment: a name or description with embedded newlines (YAML block text)
        # would otherwise add fake list items or headings to the analyst prompt.
        segs = "\nThe client has defined these audience segments; keep their names and shares:\n" + "\n".join(
            f"- {' '.join(s.name.split())} (share {s.share}{_given_numbers(s)}): "
            f"{_cut(s.description, MAX_PROMPT_DESC)}"
            for s in sc.segments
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
    return normalise(apply_client_segments(sc, bound(world, keep_all_segments=bool(sc.segments))))


# The world model is replayed into every persona prompt and the forecast prompt. The model is
# asked for 3-6 segments and a few sentences; a runaway answer must not multiply that cost.
MAX_SEGMENTS, MAX_LIST, MAX_SUMMARY, MAX_LINE, MAX_NAME = 12, 12, 2000, 300, 80


def _cut(text, n: int) -> str:
    return " ".join(str(text or "").split())[:n].strip()


def bound(world: WorldModel, keep_all_segments: bool = False) -> WorldModel:
    """Length- and count-bound a model-written world. Client-defined segments are binding, so
    their count is never trimmed (apply_client_segments replaces the model's anyway)."""
    world.summary = _cut(world.summary, MAX_SUMMARY)
    world.key_facts = [t for t in (_cut(x, MAX_LINE) for x in world.key_facts) if t][:MAX_LIST]
    world.fault_lines = [t for t in (_cut(x, MAX_LINE) for x in world.fault_lines) if t][:MAX_LIST]
    for st in world.stakeholders[:MAX_LIST]:
        st.name, st.role = _cut(st.name, MAX_NAME), _cut(st.role, MAX_NAME)
        st.likely_position = _cut(st.likely_position, MAX_LINE)
    world.stakeholders = world.stakeholders[:MAX_LIST]
    segs = world.segments
    if not keep_all_segments and len(segs) > MAX_SEGMENTS:
        usable = lambda sg: sg.share if math.isfinite(sg.share) and sg.share > 0 else 0.0
        keep = sorted(range(len(segs)), key=lambda i: usable(segs[i]), reverse=True)[:MAX_SEGMENTS]
        segs = [segs[i] for i in sorted(keep)]  # largest shares, original order; normalise rescales
    for sg in segs:
        if not keep_all_segments:  # client names are matched against these; the client's own name wins anyway
            sg.name = _cut(sg.name, MAX_NAME)
        sg.description = _cut(sg.description, MAX_LINE)
    world.segments = segs
    return world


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
    if math.isinf(total):  # finite but huge shares (1e308 each) overflow the sum: rescale by the largest first
        top, raw_share = max(share(s) for s in segs), share
        share = lambda s: raw_share(s) / top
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
