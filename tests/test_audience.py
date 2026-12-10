"""A premise can be aimed at some segments of the public."""

import asyncio

import pytest

from zerkalo.cli import main
from zerkalo.compare import table
from zerkalo.config import Premise, Scenario, ScenarioError, load_scenario
from zerkalo.llm import MockLLM
from zerkalo.simulation import Simulation

SEGMENTS = [{"name": "Drivers & commuters", "share": 0.5}, {"name": "Students", "share": 0.5}]


def scenario(audience=None, **premise) -> Scenario:
    p = {"label": "a", "text": "t", "reach": 1.0, "inject_round": 1, **premise}
    if audience is not None:
        p["audience"] = audience
    return Scenario(name="x", proposition="y", segments=SEGMENTS, n_agents=80, n_llm_agents=0, rounds=1,
                    active_fraction=1.0, premise=Premise(**p))


def reached(sc: Scenario) -> dict:
    """Share of each segment that saw the premise (round 1: only the source's followers can)."""
    res = asyncio.run(Simulation(sc, MockLLM()).run())
    return {name: s["exposed"] for name, s in res.spread["segments"].items()}


def test_only_the_targeted_segment_hears_the_source():
    shares = reached(scenario(["students"]))  # case does not matter
    assert shares["Drivers & commuters"] == 0 and shares["Students"] > 0.3  # not everyone is online


def test_reach_is_a_share_of_the_audience():
    some, all_ = reached(scenario("Students", reach=0.25)), reached(scenario("Students", reach=1.0))
    assert 0 < some["Students"] <= 0.25 < all_["Students"]


def test_no_audience_and_every_segment_are_the_same_run():
    run = lambda sc: asyncio.run(Simulation(sc, MockLLM()).run()).timeline
    assert run(scenario(reach=0.3)) == run(scenario([s["name"] for s in SEGMENTS], reach=0.3))
    assert scenario([]).premise.audience == [] and scenario(None).premise.audience == []


def test_unknown_segment_is_refused_with_the_names_that_exist():
    with pytest.raises(ValueError, match="'Pensioners' is not one of the segments .*Students"):
        scenario(["Pensioners"])


def test_audience_needs_client_segments():
    with pytest.raises(ValueError, match="must list its `segments`"):
        Scenario(name="x", proposition="y", variants=[Premise(label="v", text="t", audience=["Students"])])


YAML = """name: x
proposition: y
n_agents: 40
n_llm_agents: 4
rounds: 2
segments:
  - {name: Students, share: 0.5}
  - {name: Pensioners, share: 0.5}
premise: {label: young, text: same words, audience: Students}
variants:
  - {label: old, text: same words, audience: [Pensioners]}
"""


def test_yaml_compare_of_one_message_aimed_two_ways(tmp_path, capsys):
    f = tmp_path / "s.yaml"
    f.write_text(YAML, encoding="utf-8")
    assert [p.audience for p in load_scenario(f).all_premises()] == [["Students"], ["Pensioners"]]
    assert main(["check", str(f)]) == 0
    assert "young (to Students), old (to Pensioners)" in capsys.readouterr().out
    assert main(["compare", str(f), "--mock", "--out", str(tmp_path / "o")]) == 0
    text = next((tmp_path / "o").rglob("comparison.md")).read_text(encoding="utf-8")
    assert "(to Students) same words" in text and "(to Pensioners) same words" in text


def test_misspelt_audience_in_yaml_is_a_scenario_error(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text(YAML.replace("audience: Students", "audience: Studnets"), encoding="utf-8")
    with pytest.raises(ScenarioError, match="Studnets"):
        load_scenario(f)
