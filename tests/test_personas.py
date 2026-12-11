"""Population building survives a misbehaving persona LLM (short or empty batches)."""

from __future__ import annotations

import asyncio

from zerkalo.config import Scenario
from zerkalo.llm import MockLLM
from zerkalo.personas import build_population
from zerkalo.schemas import PersonaBatch, WorldModel


def run(coro):
    return asyncio.run(coro)


def scenario(n_agents, n_llm) -> Scenario:
    return Scenario(name="t", proposition="p", n_agents=n_agents, n_llm_agents=n_llm)


def world():
    return run(MockLLM().structured("s", "p", WorldModel, role="analyst", hint={}))


def test_population_totals_n_agents_with_mock_llm():
    sc = scenario(60, 10)
    agents = run(build_population(sc, world(), MockLLM()))
    assert len(agents) == 60
    assert sum(a.is_llm for a in agents) == 10


def test_short_llm_batches_are_topped_up_not_looping():
    """Model returns 1 persona per call even when 5 are asked: top-ups bound the retries."""
    calls = {"n": 0}

    class ShortLLM(MockLLM):
        async def structured(self, system, prompt, schema, *, role, hint=None):
            out = await super().structured(system, prompt, schema, role=role, hint=hint)
            calls["n"] += 1
            if schema is PersonaBatch:
                return PersonaBatch(personas=out.personas[:1])
            return out

    agents = run(build_population(scenario(40, 8), world(), ShortLLM()))
    assert len(agents) == 40
    assert len(agents) == sum(a.is_llm for a in agents) + sum(not a.is_llm for a in agents)
    # first batch + bounded top-ups (never an infinite loop)
    assert calls["n"] <= 4 * 4


def test_empty_llm_batches_still_yield_a_full_procedural_public():
    class EmptyLLM(MockLLM):
        async def structured(self, system, prompt, schema, *, role, hint=None):
            out = await super().structured(system, prompt, schema, role=role, hint=hint)
            if schema is PersonaBatch:
                return PersonaBatch(personas=[])
            return out

    agents = run(build_population(scenario(30, 12), world(), EmptyLLM()))
    assert len(agents) == 30
    assert all(not a.is_llm for a in agents)


def test_failing_persona_llm_does_not_abort_setup():
    """A rate-limited or refusing backend raises ZerkaloLLMError: setup must survive it
    and let the procedural crowd fill the public, exactly as per-agent decisions do."""
    from zerkalo.llm import ZerkaloLLMError

    class RateLimited(MockLLM):
        async def structured(self, system, prompt, schema, *, role, hint=None):
            if role == "analyst":
                raise ZerkaloLLMError("rate limited after retries")
            return await super().structured(system, prompt, schema, role=role, hint=hint)

    agents = run(build_population(scenario(24, 8), world(), RateLimited()))
    assert len(agents) == 24
    assert sum(a.is_llm for a in agents) == 0


def test_implausible_llm_ages_are_replaced():
    import asyncio

    from zerkalo.config import Scenario
    from zerkalo.personas import build_population
    from zerkalo.schemas import PersonaBatch, PersonaDraft, Segment, WorldModel

    class Fake:
        async def structured(self, system, prompt, schema, *, role, hint=None):
            d = lambda age: PersonaDraft(name="X", age=age, occupation="o", city="c", bio="", values=[], media_diet=[],
                                         stance=0, certainty=0.5, voice="v")
            return PersonaBatch(personas=[d(-3), d(450), d(42)])

    sc = Scenario(name="t", proposition="p", n_agents=3, n_llm_agents=3)
    w = WorldModel(summary="", key_facts=[], stakeholders=[], fault_lines=[],
                   segments=[Segment(name="s", share=1, description="", baseline_stance=0, susceptibility=0.5)])
    ages = [a.age for a in asyncio.run(build_population(sc, w, Fake()))]
    assert ages[2] == 42 and all(16 <= x <= 110 for x in ages)


def test_large_llm_segments_are_filled_beyond_three_batches():
    """Personas come 10 per call: a segment needing 45 must get 45, not a silent cap of 30."""
    from zerkalo.schemas import Segment

    w = world()
    w.segments = [Segment(name="s", share=1, description="", baseline_stance=0, susceptibility=0.5)]
    agents = run(build_population(scenario(60, 45), w, MockLLM()))
    assert len(agents) == 60
    assert sum(a.is_llm for a in agents) == 45


def test_llm_persona_text_is_length_bounded():
    """Persona text is replayed into every round's prompt: runaway fields are trimmed."""
    from zerkalo.personas import MAX_BIO, MAX_ITEM, MAX_ITEMS, MAX_SHORT
    from zerkalo.schemas import PersonaDraft, Segment

    class Fake:
        async def structured(self, system, prompt, schema, *, role, hint=None):
            return PersonaBatch(personas=[PersonaDraft(
                name="N" * 5000, age=40, occupation="o" * 900, city="c\n" * 400, bio="b " * 5000,
                values=["v" * 300] * 200 + ["", "  "], media_diet=["m"] * 500, stance=0, certainty=0.5,
                voice="  ")])

    sc = Scenario(name="t", proposition="p", n_agents=1, n_llm_agents=1)
    w = WorldModel(summary="", key_facts=[], stakeholders=[], fault_lines=[],
                   segments=[Segment(name="s", share=1, description="", baseline_stance=0, susceptibility=0.5)])
    (a,) = run(build_population(sc, w, Fake()))
    assert a.is_llm
    assert len(a.name) <= MAX_SHORT and len(a.occupation) <= MAX_SHORT and len(a.city) <= MAX_SHORT
    assert "\n" not in a.city and len(a.bio) <= MAX_BIO
    assert len(a.values) == MAX_ITEMS and all(len(v) <= MAX_ITEM for v in a.values)
    assert len(a.media_diet) == MAX_ITEMS and a.voice == "plain"


def test_one_segments_failed_batch_does_not_skew_the_segment_mix():
    from zerkalo.llm import ZerkaloLLMError
    from zerkalo.personas import _allocate, _top_up
    from zerkalo.schemas import Segment

    w = world()
    w.segments = [Segment(name="A", share=0.5, description="", baseline_stance=0, susceptibility=0.5),
                  Segment(name="B", share=0.5, description="", baseline_stance=0, susceptibility=0.5)]

    class FailsForB(MockLLM):
        async def structured(self, system, prompt, schema, *, role, hint=None):
            if schema is PersonaBatch and "Segment: B" in prompt:
                raise ZerkaloLLMError("rate limited")
            return await super().structured(system, prompt, schema, role=role, hint=hint)

    agents = run(build_population(scenario(100, 40), w, FailsForB()))
    assert len(agents) == 100
    assert sum(a.segment == "A" for a in agents) == 50 == sum(a.segment == "B" for a in agents)
    # A segment already over its target (rounding) is never filled further, and totals hold.
    assert _top_up(10, [0.5, 0.5], [6, 0]) == [0, 4]
    assert _top_up(7, [0.3, 0.7], [0, 0]) == _allocate(7, [0.3, 0.7])


def test_runaway_world_model_is_count_and_length_bounded():
    from zerkalo.schemas import Segment, Stakeholder
    from zerkalo.world import MAX_LINE, MAX_SEGMENTS, MAX_SUMMARY, bound, normalise

    w = world()
    w.summary = "word " * 5000
    w.key_facts = ["f" * 5000] * 50
    w.fault_lines = ["", "x"] * 40
    w.stakeholders = [Stakeholder(name="n" * 500, role="r", likely_position="p" * 900)] * 30
    w.segments = [Segment(name=f"S{i} " + "x" * 300, share=i + 1, description="d" * 2000,
                          baseline_stance=0, susceptibility=0.5) for i in range(40)]
    w = normalise(bound(w))
    assert len(w.summary) <= MAX_SUMMARY
    assert len(w.key_facts) == 12 and all(len(f) <= MAX_LINE for f in w.key_facts)
    assert w.fault_lines == ["x"] * 12
    assert len(w.stakeholders) == 12 and len(w.stakeholders[0].name) <= 80
    assert len(w.segments) == MAX_SEGMENTS
    assert [s.name.split()[0] for s in w.segments] == [f"S{i}" for i in range(28, 40)]  # largest shares kept
    assert abs(sum(s.share for s in w.segments) - 1) < 1e-9
    assert all(len(s.name) <= 80 and len(s.description) <= MAX_LINE for s in w.segments)
    agents = run(build_population(scenario(50, 0), w, MockLLM()))
    assert len(agents) == 50


def test_huge_model_shares_do_not_overflow_to_an_empty_public():
    # Two shares of 1e308 sum to inf: every share became 0 and a 50-agent public shrank to 2.
    from zerkalo.schemas import Segment
    from zerkalo.world import normalise

    seg = lambda n: Segment(name=n, share=1e308, description="", baseline_stance=0, susceptibility=0.5)
    w = normalise(WorldModel(summary="s", key_facts=[], stakeholders=[], fault_lines=[], segments=[seg("a"), seg("b")]))
    assert [s.share for s in w.segments] == [0.5, 0.5]
    agents = run(build_population(scenario(50, 0), w, MockLLM()))
    assert len(agents) == 50


def test_later_persona_batches_ask_for_different_people_not_the_same_request():
    """A segment needing 25 LLM personas is asked in batches of 10; each later batch names the people
    who already exist, instead of resending the identical request (3 copies of the same 10 people)."""
    prompts: list[str] = []

    class Recording(MockLLM):
        async def structured(self, system, prompt, schema, *, role, hint=None):
            if schema is PersonaBatch:
                prompts.append(prompt)
            return await super().structured(system, prompt, schema, role=role, hint=hint)

    w = world()
    w.segments = w.segments[:1]
    w.segments[0].share = 1.0
    agents = run(build_population(scenario(30, 25), w, Recording()))
    assert len(prompts) == 3 and len(set(prompts)) == 3
    assert "Write 10 personas" in prompts[0] and "already exist" not in prompts[0]
    assert "Write 5 personas" in prompts[2] and "write 5 different ones" in prompts[2]
    first_names = {a.name for a in agents[:10]}
    assert all(name in prompts[1] for name in first_names)
    llm = [(a.name, a.age, a.occupation) for a in agents if a.is_llm]
    assert len(llm) == 25 and len(set(llm)) > 10  # the mock answers each distinct request differently


def test_batch_size_does_not_rewrite_the_proposition_or_world_text():
    """The batch size used to be patched into the finished prompt with str.replace, which also
    rewrote a proposition or summary containing "Write <n>" ("Write 25 laws" -> "Write 10 laws")."""
    prompts: list[str] = []

    class Recording(MockLLM):
        async def structured(self, system, prompt, schema, *, role, hint=None):
            if schema is PersonaBatch:
                prompts.append(prompt)
            return await super().structured(system, prompt, schema, role=role, hint=hint)

    w = world()
    w.segments = w.segments[:1]
    w.segments[0].share = 1.0
    w.summary = "Deputies want to Write 25 laws a year."
    sc = scenario(30, 25)
    sc.proposition = "Parliament should Write 25 laws a year"
    run(build_population(sc, w, Recording()))
    assert len(prompts) == 3
    for p in prompts:
        assert "Parliament should Write 25 laws a year" in p and "Deputies want to Write 25 laws a year." in p
    assert "Write 10 personas" in prompts[0] and "Write 5 personas" in prompts[2]


def test_list_item_too_large_for_a_float_is_a_validation_error():
    # A model's 10**400 in a values list made math.isfinite raise OverflowError, which is not a
    # ValueError: it escaped the LLM error handling instead of failing the batch cleanly.
    import pytest
    from pydantic import ValidationError

    p = {"name": "a", "age": 30, "occupation": "o", "city": "c", "bio": "b", "values": [10 ** 400, 7],
         "media_diet": [], "stance": 0, "certainty": 0.5, "voice": "v"}
    with pytest.raises(ValidationError):
        PersonaBatch.model_validate({"personas": [p]})
    p["values"] = [7]
    assert PersonaBatch.model_validate({"personas": [p]}).personas[0].values == ["7"]
