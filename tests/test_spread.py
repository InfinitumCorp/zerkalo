"""summary.json → spread: the premise's cascade, amplifiers, critics and segment reach."""

import asyncio
import json

import networkx as nx

from zerkalo.cli import main
from zerkalo.config import load_scenario
from zerkalo.llm import MockLLM
from zerkalo.personas import Agent
from zerkalo.simulation import Post, Simulation
from zerkalo.spread import format_spread, premise_spread

EXAMPLE = "examples/weekend-pedestrian/scenario.yaml"


def _agent(i, segment="A"):
    return Agent(id=i, name=f"P{i}", segment=segment, age=30, occupation="x", city="y", bio="", values=[],
                 media_diet=[], stance=0.0, initial_stance=0.0, certainty=0.5, susceptibility=0.5, activity=0.5)


def _share(pid, author, parent, root=0):
    return Post(pid, 2, author, f"P{author}", "repost", "msg", 0.8, parent=parent, root=root, premise=True)


def _comment(pid, author, stance, likes=0, text="no"):
    return Post(pid, 3, author, f"P{author}", "comment", text, stance, parent=0, root=0, likes=likes)


def test_cascade_amplifiers_critics_and_segments():
    agents = [_agent(0), _agent(1), _agent(2), _agent(3, "B"), _agent(4, "B")]
    g = nx.DiGraph([(1, 0), (2, 0), (3, 1)])
    posts = [
        Post(0, 1, -1, "Source", "premise", "msg", 0.8, root=0, premise=True, likes=2),
        _share(1, 0, 0),      # 0 shares the source
        _share(2, 1, 1),      # 1 shares 0's share
        _share(3, 2, 2),      # 2 shares 1's share
        _share(4, 3, 0),      # 3 shares the source, nobody follows on
        _comment(5, 4, -0.9, likes=1, text="quiet"),
        _comment(6, 4, -0.9, likes=5, text="loud"),
        _comment(7, 0, 0.9),                         # agrees: not a critic
        _comment(8, 1, -0.1),                        # barely disagrees: not a critic
        Post(9, 3, 2, "P2", "post", "unrelated", -0.9, root=9),
    ]
    s = premise_spread(posts, agents, {0, 1, 2, 3}, g, 0.8)
    assert (s["shares"], s["sharers"], s["comments"], s["depth"], s["likes"]) == (4, 4, 4, 3, 2)
    assert [(p["id"], p["passed_on"]) for p in s["amplifiers"]] == [(0, 2), (1, 1), (2, 0), (3, 0)]
    assert s["amplifiers"][0]["followers"] == 2
    assert s["critics"] == [{"id": 4, "name": "P4", "segment": "B", "comments": 2, "text": "loud"}]
    assert s["segments"] == {"A": {"exposed": 1.0, "shared": 1.0}, "B": {"exposed": 0.5, "shared": 0.5}}


def test_a_premise_against_the_proposition_counts_supporters_as_critics():
    posts = [Post(0, 1, -1, "Source", "premise", "msg", -0.8, root=0, premise=True), _comment(1, 0, 0.7)]
    s = premise_spread(posts, [_agent(0)], set(), nx.DiGraph([(0, 0)]), -0.8)
    assert [p["id"] for p in s["critics"]] == [0]
    assert premise_spread(posts, [_agent(0)], set(), nx.DiGraph([(0, 0)]), 0.0)["critics"] == []


def test_nothing_happened():
    s = premise_spread([], [_agent(0)], set(), nx.DiGraph(), 0.8)
    assert (s["shares"], s["sharers"], s["depth"], s["amplifiers"], s["critics"]) == (0, 0, 0, [], [])
    assert format_spread(s) == "Premise shared by 0 people (longest chain 0), 0 comment(s) in its threads"


def test_run_records_spread_and_baseline_does_not():
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds = 60, 4, 6
    sim = Simulation(sc, MockLLM())
    asyncio.run(sim.setup())
    res = asyncio.run(sim.fork(sc.premise).run())
    spread = res.summary()["spread"]
    assert spread["shares"] >= spread["sharers"] > 0
    json.dumps(spread)
    assert "spread" not in asyncio.run(sim.fork(None).run()).summary()


def test_run_command_prints_spread(tmp_path, capsys):
    assert main(["run", EXAMPLE, "--mock", "--rounds", "4", "--out", str(tmp_path)]) == 0
    assert "Premise shared by" in capsys.readouterr().out
