import asyncio
import json
from pathlib import Path

import pytest

from zerkalo.cli import main
from zerkalo.compare import compare, paired, rank, supports, table
from zerkalo.config import Premise, load_scenario
from zerkalo.llm import MockLLM
from zerkalo.network import build_graph
from zerkalo.personas import _allocate
from zerkalo.report import generate
from zerkalo.simulation import Simulation

EXAMPLE = Path(__file__).parents[1] / "examples" / "weekend-pedestrian" / "scenario.yaml"


def small():
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds = 120, 12, 8
    return sc


def run(coro):
    return asyncio.run(coro)


def test_allocate_sums_exactly():
    assert sum(_allocate(97, [0.32, 0.22, 0.2, 0.16, 0.1])) == 97
    assert _allocate(10, [0.5, 0.5]) == [5, 5]


def test_population_and_graph():
    sc = small()
    sim = Simulation(sc, MockLLM())
    run(sim.setup())
    assert len(sim.agents) == 120
    assert sum(a.is_llm for a in sim.agents) == 12
    assert {a.segment for a in sim.agents} == {s.name for s in sc.segments}
    assert all(-1 <= a.stance <= 1 for a in sim.agents)
    g = sim.graph
    assert g.number_of_edges() > 120
    assert not any(u == v for u, v in g.edges)
    assert max(a.influence for a in sim.agents) == 1.0


def test_run_is_deterministic():
    a = run(Simulation(small(), MockLLM()).run())
    b = run(Simulation(small(), MockLLM()).run())
    assert a.timeline == b.timeline
    assert len(a.timeline) == 9


def test_premise_beats_baseline_and_is_seen():
    sc = small()
    base = Simulation(sc, MockLLM())
    run(base.setup())
    with_premise = run(base.fork(sc.premise).run()).summary()
    without = run(base.fork(None).run()).summary()
    assert with_premise["exposure"] > 0.1
    assert without["exposure"] == 0
    assert with_premise["final_support"] > without["final_support"]


def test_opposing_premise_lowers_support():
    sc = small()
    base = Simulation(sc, MockLLM())
    run(base.setup())
    pro = run(base.fork(sc.premise).run()).summary()
    anti = run(base.fork(Premise(label="X", text="It will be chaos for everyone.", stance=-0.9)).run()).summary()
    assert anti["final_support"] < pro["final_support"]


def test_save_report_and_compare(tmp_path):
    sc = small()
    res = run(Simulation(sc, MockLLM()).run())
    out = res.save(tmp_path / "r1")
    fc = run(generate(out, MockLLM()))
    assert fc.headline
    for f in ("summary.json", "agents.json", "timeline.json", "posts.jsonl", "report.md", "report.html"):
        assert (out / f).exists(), f
    assert "<svg" in (out / "report.html").read_text(encoding="utf-8")
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["agents"] == 120

    results = run(compare(sc, MockLLM(), tmp_path / "cmp"))
    assert len(results) == 4  # baseline + A, B, C
    ranked = rank(sc, results)
    s = [r.summary()["final_support"] for r in ranked]
    assert s == sorted(s, reverse=True)
    assert (tmp_path / "cmp" / "comparison.md").exists()


def test_cli_end_to_end(tmp_path, capsys):
    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "4", "--out", str(tmp_path)]) == 0
    run_path = next(tmp_path.iterdir())
    assert (run_path / "report.html").exists()
    assert main(["interview", str(run_path), "--agent", "0", "--ask", "Why do you feel that way?", "--mock"]) == 0
    assert "mock" in capsys.readouterr().out
    assert main(["init", str(tmp_path / "new")]) == 0
    assert load_scenario(tmp_path / "new" / "scenario.yaml").premise is not None


def test_seed_file_cannot_escape(tmp_path):
    scenario = tmp_path / "scenario"
    scenario.mkdir()
    (tmp_path / "secret.txt").write_text("nope", encoding="utf-8")
    (scenario / "ok.txt").write_text("visible", encoding="utf-8")
    (scenario / "scenario.yaml").write_text("name: x\nproposition: y\nseed_files:\n  - ../secret.txt\n", encoding="utf-8")
    sc = load_scenario(scenario / "scenario.yaml")
    with pytest.raises(ValueError, match="escapes"):
        sc.seed_text()
    sc.seed_files = ["ok.txt"]
    assert "visible" in sc.seed_text()


def test_compare_label_cannot_escape(tmp_path):
    sc = small()
    sc.n_agents, sc.rounds = 20, 1
    sc.variants = []
    sc.premise = Premise(label="../escape", text="hello", stance=0.2)
    with pytest.raises(ValueError, match="folder name"):
        run(compare(sc, MockLLM(), tmp_path / "cmp", include_baseline=False))
    assert not (tmp_path / "escape").exists()


def test_agent_actions_are_grounded_in_feed():
    from zerkalo.schemas import AgentAction
    from zerkalo.simulation import Post

    feed = [Post(3, 1, 9, "Z", "post", "t", 0.1)]
    bad = AgentAction(action="like", target_post_id=42, text=None, new_stance=0.0, reasoning="")
    good = AgentAction(action="like", target_post_id=3, text=None, new_stance=0.0, reasoning="")
    assert Simulation._ground(bad, feed).target_post_id is None
    assert Simulation._ground(good, feed).target_post_id == 3


def test_scenario_rejects_degenerate_sizes(tmp_path):
    import pytest
    from pydantic import ValidationError
    from zerkalo.config import Scenario, load_scenario
    for bad in ({"n_agents": 0}, {"rounds": 0}, {"active_fraction": 1.5}):
        with pytest.raises(ValidationError):
            Scenario(name="x", proposition="p", **bad)
    f = tmp_path / "empty.yaml"
    f.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_scenario(f)


def test_cli_user_errors_exit_cleanly(tmp_path, capsys):
    from zerkalo.cli import main
    assert main(["run", str(tmp_path / "nope.yaml"), "--mock"]) == 2
    assert main(["report", str(tmp_path / "nodir"), "--mock"]) == 2
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed", encoding="utf-8")
    assert main(["run", str(bad), "--mock"]) == 2
    assert "error:" in capsys.readouterr().err


class _FlakyLLM(MockLLM):
    """Agent calls fail for some agents and complete in a scrambled order."""

    def __init__(self, delays):
        super().__init__()
        self._delays = list(delays)
        self._n = 0

    async def structured(self, system, prompt, schema, **kw):
        if kw.get("role") == "agent":
            self._n += 1
            await asyncio.sleep(self._delays[self._n % len(self._delays)])
            if hash(prompt) % 2 == 0 or "Segment" in prompt and self._n % 3 == 0:
                from zerkalo.llm import ZerkaloLLMError
                raise ZerkaloLLMError("boom")
        return await super().structured(system, prompt, schema, **kw)


def test_fallback_rng_independent_of_completion_order():
    import zerkalo.simulation as simmod  # noqa: F401

    def go(delays):
        r = run(Simulation(small(), _FlakyLLM(delays)).run())
        return [(a.id, round(a.stance, 9)) for a in r.agents]

    # same failing set is not guaranteed across hash seeds, so compare same-process runs
    assert go([0.0, 0.003, 0.001]) == go([0.002, 0.0, 0.004])


def test_duplicate_premise_labels_rejected():
    from zerkalo.config import Scenario
    base = dict(name="x", proposition="p")
    with pytest.raises(ValueError, match="duplicate"):
        Scenario(**base, variants=[{"label": "A", "text": "one"}, {"label": "a", "text": "two"}])
    with pytest.raises(ValueError, match="duplicate"):
        Scenario(**base, variants=[{"label": "baseline", "text": "one"}])
    Scenario(**base, variants=[{"label": "A", "text": "one"}, {"label": "B", "text": "two"}])


def test_allocate_normalises_shares_and_segment_validation():
    from pydantic import ValidationError
    from zerkalo.config import Scenario
    assert sum(_allocate(100, [0.5, 0.5, 0.5])) == 100
    assert sum(_allocate(100, [0.1, 0.1])) == 100
    assert _allocate(10, [0.0, 0.0]) == [0, 0]
    base = dict(name="x", proposition="p")
    with pytest.raises(ValidationError):
        Scenario(**base, segments=[{"name": "a", "share": -0.1}])
    with pytest.raises(ValueError, match="positive"):
        Scenario(**base, segments=[{"name": "a", "share": 0}])


def test_world_normalise_sanitises_llm_segments():
    from zerkalo.schemas import Segment, WorldModel
    from zerkalo.world import normalise
    seg = lambda n, s, b, u: Segment(name=n, share=s, description="", baseline_stance=b, susceptibility=u)
    w = WorldModel(summary="", key_facts=[], stakeholders=[], fault_lines=[],
                   segments=[seg("a", 3, 5, -2), seg("b", -1, -9, 7), seg("c", 1, 0, 0.5)])
    out = normalise(w)
    assert abs(sum(s.share for s in out.segments) - 1) < 1e-9
    assert all(-1 <= s.baseline_stance <= 1 and 0 <= s.susceptibility <= 1 for s in out.segments)
    assert out.segments[1].share == 0
    empty = normalise(WorldModel(summary="", key_facts=[], stakeholders=[], fault_lines=[], segments=[]))
    assert len(empty.segments) == 1 and empty.segments[0].share == 1
    zero = normalise(WorldModel(summary="", key_facts=[], stakeholders=[], fault_lines=[], segments=[seg("z", 0, 0, 0)]))
    assert zero.segments[0].share == 0


def test_premise_must_land_inside_run(tmp_path, capsys):
    from pydantic import ValidationError
    from zerkalo.config import Scenario
    base = dict(name="x", proposition="p", rounds=3)
    with pytest.raises(ValueError, match="after the last round"):
        Scenario(**base, variants=[{"label": "A", "text": "one", "inject_round": 4}])
    with pytest.raises(ValidationError):
        Scenario(**base, variants=[{"label": "A", "text": "one", "inject_round": 0}])
    sc = Scenario(**base, variants=[{"label": "A", "text": "one", "inject_round": 3}])
    sc.base_dir = tmp_path
    longer = sc.with_rounds(5)
    assert longer.rounds == 5 and longer.base_dir == tmp_path and sc.rounds == 3
    with pytest.raises(ValueError, match="after the last round"):
        sc.with_rounds(2)
    # CLI --rounds override that strands the premise is a clean user error, not a silent baseline copy
    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "1", "--out", str(tmp_path / "o")]) == 2
    assert "after the last round" in capsys.readouterr().err
    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "0", "--out", str(tmp_path / "o")]) == 2


def test_usage_is_per_run_and_run_seed():
    sc = small()
    llm = MockLLM()
    base = Simulation(sc, llm)
    first = run(base.run())
    assert first.usage["calls"] == llm.usage.calls  # fresh run pays for setup + its own calls
    assert first.seed == sc.random_seed and first.summary()["run_seed"] == sc.random_seed
    calls_before = llm.usage.calls
    second = run(base.fork(sc.premise).run())
    assert second.usage["calls"] == llm.usage.calls - calls_before  # not cumulative across forks
    # an explicit run_seed changes the run's randomness but not the public
    a = run(base.fork(None).run(run_seed=sc.random_seed))
    b = run(base.fork(None).run(run_seed=sc.random_seed + 1))
    c = run(base.fork(None).run(run_seed=sc.random_seed + 1))
    assert b.seed == sc.random_seed + 1 and b.timeline == c.timeline
    assert a.timeline != b.timeline
    assert [x.initial_stance for x in a.agents] == [x.initial_stance for x in b.agents]


def test_compare_over_seeds(tmp_path, capsys):
    sc = small()
    results = run(compare(sc, MockLLM(), tmp_path / "cmp", seeds=3))
    assert all(len(r.replicates) == 2 for r in results)
    assert all({s["run_seed"] for s in r.replicates} == {sc.random_seed + 1, sc.random_seed + 2} for r in results)
    reps = json.loads((tmp_path / "cmp" / "baseline" / "replicates.json").read_text(encoding="utf-8"))
    assert [s["run_seed"] for s in reps] == [sc.random_seed, sc.random_seed + 1, sc.random_seed + 2]
    md = (tmp_path / "cmp" / "comparison.md").read_text(encoding="utf-8")
    assert "mean over 3 seeds" in md and "| Range |" in md and "| vs baseline | Wins |" in md
    by = {(r.premise.label if r.premise else "baseline"): r for r in results}
    for label, r in by.items():
        if label == "baseline":
            continue
        d, wins, n = paired(sc, r, by["baseline"])
        diffs = [v - b for v, b in zip(supports(r), supports(by["baseline"]))]
        assert n == 3 and d == pytest.approx(sum(diffs) / 3)
        assert wins == sum(1 for x in diffs if (x > 0 if sc.goal == "increase" else x < 0))
        assert f"| {label} |" in md and f"| {d:+.1%} | {wins}/3 |" in md
    # without a baseline there is nothing to pair against
    no_base = run(compare(sc, MockLLM(), tmp_path / "nb", include_baseline=False, seeds=2))
    assert "vs baseline" not in table(sc, no_base) and "| Range |" in table(sc, no_base)
    with pytest.raises(ValueError):
        run(compare(sc, MockLLM(), tmp_path / "bad", seeds=0))
    assert main(["compare", str(EXAMPLE), "--mock", "--seeds", "2", "--out", str(tmp_path / "cli")]) == 0
    assert "mean over 2 seeds" in capsys.readouterr().out


def test_run_ensemble_over_seeds(tmp_path, capsys):
    sc = small()
    sim = Simulation(sc, MockLLM())
    res = run(sim.run())
    assert res.ensemble() == {} and "ensemble" not in res.summary()
    for k in (1, 2):
        res.replicates.append(run(sim.fork(sim.premise).run(run_seed=sc.random_seed + k)).summary())
    en = res.summary()["ensemble"]
    sup = [res.summary()["final_support"]] + [s["final_support"] for s in res.replicates]
    assert en["seeds"] == [sc.random_seed, sc.random_seed + 1, sc.random_seed + 2]
    assert en["final_support_min"] == min(sup) and en["final_support_max"] == max(sup)
    assert en["final_support_mean"] == pytest.approx(sum(sup) / 3, abs=1e-4)
    out = tmp_path / "cli"
    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "3", "--seeds", "3", "--out", str(out)]) == 0
    assert "Ensemble over 3 seeds" in capsys.readouterr().out
    rd = next(p for p in out.iterdir() if p.is_dir())
    assert len(json.loads((rd / "replicates.json").read_text(encoding="utf-8"))) == 3
    assert json.loads((rd / "summary.json").read_text(encoding="utf-8"))["ensemble"]["seeds"][2] == sc.random_seed + 2
    assert "Ensemble (3 seeds)" in (rd / "report.md").read_text(encoding="utf-8")
    assert main(["run", str(EXAMPLE), "--mock", "--seeds", "0", "--out", str(out)]) == 2


def test_sweep_reach_curve(tmp_path, capsys):
    from zerkalo.sweep import parse_values, pick_premise, sweep

    sc = small()
    assert parse_values("reach", "0.3, 0.1,,0.3") == [0.3, 0.1]
    assert parse_values("inject_round", "1,3") == [1, 3]
    assert parse_values("reach", "0:0.3:0.1") == [0.0, 0.1, 0.2, 0.3]
    assert parse_values("stance", "-0.5:0.5:0.5,0") == [-0.5, 0.0, 0.5]
    assert parse_values("inject_round", "1:5:2") == [1, 3, 5]
    for param, raw in [("reach", "1.5"), ("stance", "-2"), ("inject_round", "0"), ("reach", "x"), ("reach", ","),
                       ("volume", "1"), ("reach", "0:1"), ("reach", "0:1:0"), ("reach", "0.5:0.1:0.1"),
                       ("reach", "0:1:0.001"), ("reach", "0:1.2:0.4")]:
        with pytest.raises(ValueError):
            parse_values(param, raw)
    with pytest.raises(ValueError):
        pick_premise(sc, "nope")
    base, points = run(sweep(sc, MockLLM(), tmp_path / "sw", "reach", [0.0, 0.4], seeds=2))
    assert [v for v, _ in points] == [0.0, 0.4]
    assert all(r.premise.reach == v and r.premise.text == sc.all_premises()[0].text for v, r in points)
    assert all(len(r.replicates) == 1 for _, r in points) and base.premise is None
    assert points[0][1].timeline != points[1][1].timeline  # reach changes who sees the premise
    data = json.loads((tmp_path / "sw" / "sweep.json").read_text(encoding="utf-8"))
    assert data["param"] == "reach" and [p["value"] for p in data["points"]] == [0.0, 0.4]
    assert all(p["seeds"] == 2 for p in data["points"])
    md = (tmp_path / "sw" / "sweep.md").read_text(encoding="utf-8")
    assert "| reach |" in md and "★" in md
    assert (tmp_path / "sw" / f"{sc.all_premises()[0].label}-reach-0.4" / "replicates.json").exists()
    with pytest.raises(ValueError):
        run(sweep(sc, MockLLM(), tmp_path / "late", "inject_round", [sc.rounds + 1]))
    out = tmp_path / "cli"
    assert main(["sweep", str(EXAMPLE), "--mock", "--param", "stance", "--values", "-0.8,0.8", "--out", str(out)]) == 0
    assert "Best stance:" in capsys.readouterr().out
    assert main(["sweep", str(EXAMPLE), "--mock", "--param", "reach", "--values", "2", "--out", str(out)]) == 2
    assert main(["sweep", str(EXAMPLE), "--mock", "--param", "reach", "--values", "0.1", "--seeds", "0",
                 "--out", str(out)]) == 2
