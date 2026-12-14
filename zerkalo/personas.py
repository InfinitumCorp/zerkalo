"""Step 2 — populate the public.

A small core of agents gets rich LLM-written personas and reasons with the LLM each round.
The rest of the crowd is procedural: cheap, fast agents that follow an opinion-dynamics rule.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, fields

from .config import Scenario
from .llm import CITIES, FIRST, JOBS, LAST, LLM, ZerkaloLLMError, gather_or_cancel
from .schemas import PersonaBatch, WorldModel, clamp

SYSTEM = (
    "You write realistic, varied personas for a public-opinion simulation. Each persona is a "
    "plausible ordinary member of the given audience segment, with their own life, values and "
    "media habits. Avoid caricature and avoid making everyone articulate or extreme."
)


@dataclass
class Agent:
    id: int
    name: str
    segment: str
    age: int
    occupation: str
    city: str
    bio: str
    values: list[str]
    media_diet: list[str]
    stance: float
    initial_stance: float
    certainty: float
    susceptibility: float
    activity: float
    voice: str = "plain"
    is_llm: bool = False
    influence: float = 0.0
    memory: list[str] = field(default_factory=list)

    def remember(self, line: str, keep: int = 10) -> None:
        self.memory.append(line)
        del self.memory[:-keep]

    def to_dict(self) -> dict:
        # Same dict as dataclasses.asdict (fields in order, lists copied), without its recursive deep
        # copy of every string: that was most of saving agents.json for a large public.
        return {f.name: (list(v) if isinstance(v := getattr(self, f.name), list) else v) for f in _AGENT_FIELDS}

    def copy(self) -> "Agent":
        """An independent copy (its own memory/values/media_diet lists), equal to copy.deepcopy(self)."""
        return Agent(**self.to_dict())


_AGENT_FIELDS = fields(Agent)


# LLM-written persona text is replayed into every round's agent prompt (and interviews):
# a runaway bio or a 500-item media diet would multiply token spend across the whole run.
MAX_SHORT, MAX_BIO, MAX_ITEMS, MAX_ITEM = 80, 600, 8, 60
# How many earlier personas a follow-up batch is shown; enough to steer it without the prompt growing for ever.
MAX_LISTED = 40


def _cut(text, n: int) -> str:
    return " ".join(str(text or "").split())[:n].strip()


def _items(xs) -> list[str]:
    return [t for t in (_cut(x, MAX_ITEM) for x in (xs or [])) if t][:MAX_ITEMS]


def _allocate(total: int, shares: list[float]) -> list[int]:
    # Normalise so shares that don't sum to 1 still allocate exactly `total` agents.
    norm = sum(max(s, 0.0) for s in shares)
    if not shares or norm <= 0:
        return [0] * len(shares)
    raw = [max(s, 0.0) / norm * total for s in shares]
    counts = [int(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)[: total - sum(counts)]:
        counts[i] += 1
    return counts


def _top_up(total: int, shares: list[float], have: list[int]) -> list[int]:
    """How many procedural agents each segment needs so the public totals ``total`` and every
    segment gets as close to its share as the personas it already has allow."""
    need = [max(0, t - h) for t, h in zip(_allocate(total, shares), have)]
    excess = sum(need) + sum(have) - total  # > 0 only when a segment already has more than its target
    while excess > 0:
        i = max(range(len(need)), key=lambda j: need[j])
        need[i] -= 1
        excess -= 1
    return need


async def build_population(sc: Scenario, world: WorldModel, llm: LLM) -> list[Agent]:
    rng = random.Random(sc.random_seed)
    segs = world.segments
    n_llm = min(sc.n_llm_agents, sc.n_agents)
    llm_counts = _allocate(n_llm, [s.share for s in segs])
    MAX_TOP_UPS = 3

    async def llm_batch(seg, n):
        if n == 0:
            return []
        prompt = (
            f"Proposition under debate (+1 support, -1 oppose): {sc.proposition}\n"
            f"World summary: {world.summary}\nFault lines: {'; '.join(world.fault_lines)}\n\n"
            f"Segment: {seg.name} — {seg.description}\n"
            f"Segment baseline stance: {seg.baseline_stance:+.2f}; susceptibility {seg.susceptibility:.2f}.\n"
            f"Write {n} personas from this segment. Language/culture: {sc.language}. "
            "stance in [-1,1] scattered around the baseline; certainty in [0,1]; "
            "media_diet = channels they actually use; voice = how they write online (a few words)."
        )
        out: list = []
        short = 0  # batches of 10 until n are filled; a model that keeps coming back short gets MAX_TOP_UPS tries
        while len(out) < n and short < MAX_TOP_UPS:
            k = min(10, n - len(out))
            ask = prompt.replace(f"Write {n}", f"Write {k}")
            if out:  # asked the same thing again, a model tends to write the same people again
                written = "; ".join(f"{_cut(p.name, MAX_SHORT)} ({_cut(p.occupation, MAX_SHORT)})"
                                    for p in out[-MAX_LISTED:])
                ask += f"\nAlready written, so make these new people clearly different from them: {written}"
            try:
                batch = await llm.structured(SYSTEM, ask, PersonaBatch, role="analyst",
                                             hint={"n": k, "baseline_stance": seg.baseline_stance})
            except ZerkaloLLMError:
                # Setup must survive a rate-limited / refusing backend: the procedural
                # crowd below exists to fill whatever the LLM could not deliver.
                break
            got = batch.personas[:k]
            short += len(got) < k
            out.extend(got)
        return [(seg, p) for p in out]

    drafts = [d for chunk in await gather_or_cancel(*(llm_batch(s, c) for s, c in zip(segs, llm_counts))) for d in chunk]
    # Whatever the LLM failed to deliver is made up by the procedural crowd, so the
    # public always totals n_agents even when persona batches come back short.
    # Each segment is topped up to its own target, so one segment's failed batch does not
    # shift the public's make-up toward the others (a 50/50 public turning 60/40).
    crowd_counts = _top_up(sc.n_agents, [s.share for s in segs], [sum(1 for s, _ in drafts if s is seg) for seg in segs])

    agents: list[Agent] = []
    for seg, p in drafts:
        st = clamp(p.stance)
        agents.append(Agent(
            id=len(agents), name=_cut(p.name, MAX_SHORT) or f"Respondent {len(agents)}", segment=seg.name,
            age=p.age if 16 <= p.age <= 110 else rng.randint(18, 80),  # a model's -3 or 450 is not a person
            occupation=_cut(p.occupation, MAX_SHORT), city=_cut(p.city, MAX_SHORT),
            bio=_cut(p.bio, MAX_BIO), values=_items(p.values), media_diet=_items(p.media_diet),
            stance=st, initial_stance=st,
            certainty=clamp(p.certainty, 0, 1), susceptibility=seg.susceptibility,
            activity=rng.uniform(0.6, 1.0), voice=_cut(p.voice, MAX_SHORT) or "plain", is_llm=True,
        ))
    for seg, c in zip(segs, crowd_counts):
        for _ in range(c):
            st = clamp(rng.gauss(seg.baseline_stance, 0.35))
            agents.append(Agent(
                id=len(agents), name=f"{rng.choice(FIRST)} {rng.choice(LAST)}", segment=seg.name,
                age=rng.randint(18, 80), occupation=rng.choice(JOBS), city=rng.choice(CITIES), bio="",
                values=[], media_diet=[], stance=st, initial_stance=st, certainty=rng.uniform(0.15, 0.9),
                susceptibility=seg.susceptibility, activity=rng.uniform(0.15, 0.8),
            ))
    return agents
