"""--public: the world and people of a finished run, reused."""

import json

import pytest

from zerkalo.cli import main
from zerkalo.llm import MockLLM
from zerkalo.public import load_public
from zerkalo.rundata import RunDataError
from zerkalo.schemas import PersonaBatch, WorldModel

YAML = """name: x
proposition: Close the ring road
n_agents: 60
n_llm_agents: 6
rounds: 3
segments:
  - {name: Students, share: 0.5}
  - {name: Pensioners, share: 0.5}
premise: {label: a, text: first message, inject_round: 1}
variants:
  - {label: b, text: second message, inject_round: 1}
"""


@pytest.fixture
def made(tmp_path, capsys):
    """(scenario file, folder of a finished run of it)"""
    f = tmp_path / "s.yaml"
    f.write_text(YAML, encoding="utf-8")
    assert main(["run", str(f), "--mock", "--out", str(tmp_path / "first")]) == 0
    capsys.readouterr()
    (run,) = (tmp_path / "first").iterdir()
    return f, run


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_same_scenario_on_a_reused_public_is_the_same_run_without_setup_calls(made, tmp_path, monkeypatch, capsys):
    f, run = made
    asked = []
    real = MockLLM.structured

    async def spy(self, system, prompt, schema, **kw):
        asked.append(schema)
        return await real(self, system, prompt, schema, **kw)

    monkeypatch.setattr(MockLLM, "structured", spy)
    assert main(["run", str(f), "--mock", "--public", str(run), "--out", str(tmp_path / "again")]) == 0
    (again,) = (tmp_path / "again").iterdir()
    for name in ("timeline.json", "agents.json", "world.json"):
        assert read(again / name) == read(run / name), name
    assert (again / "posts.jsonl").read_bytes() == (run / "posts.jsonl").read_bytes()
    assert WorldModel not in asked and PersonaBatch not in asked
    assert "reusing a public of 60 agents (6 LLM-driven)" in capsys.readouterr().out


def test_a_public_reused_twice_keeps_its_follow_graph(made, tmp_path):
    f, run = made
    f.write_text(YAML.replace("rounds: 3", "rounds: 3\nrandom_seed: 99"), encoding="utf-8")
    assert main(["run", str(f), "--mock", "--public", str(run), "--out", str(tmp_path / "second")]) == 0
    (second,) = (tmp_path / "second").iterdir()
    assert load_public(second).graph_seed == load_public(run).graph_seed == 7
    assert main(["run", str(f), "--mock", "--public", str(second), "--out", str(tmp_path / "third")]) == 0
    (third,) = (tmp_path / "third").iterdir()
    assert read(third / "timeline.json") == read(second / "timeline.json")
    assert (third / "posts.jsonl").read_bytes() == (second / "posts.jsonl").read_bytes()
    assert load_public(third).graph_seed == 7


def test_loaded_people_start_over(made):
    _, run = made
    public = load_public(run)
    assert any(a["stance"] != a["initial_stance"] for a in read(run / "agents.json"))
    assert all(a.stance == a.initial_stance and a.memory == [] for a in public.agents)


@pytest.mark.parametrize("command", [["compare"], ["sweep", "--param", "reach", "--values", "0.1,0.3"]])
def test_compare_and_sweep_take_a_public(made, tmp_path, command):
    f, run = made
    # The scenario's own population settings are not used: these people are.
    f.write_text(YAML.replace("n_agents: 60", "n_agents: 500"), encoding="utf-8")
    out = tmp_path / "o"
    assert main([command[0], str(f), *command[1:], "--mock", "--public", str(run), "--out", str(out)]) == 0
    sizes = {read(p)["agents"] for p in out.rglob("summary.json")}
    assert sizes == {60}


def test_a_different_proposition_is_warned_about(made, tmp_path, capsys):
    f, run = made
    f.write_text(YAML.replace("Close the ring road", "Raise the metro fare"), encoding="utf-8")
    assert main(["run", str(f), "--mock", "--public", str(run), "--out", str(tmp_path / "o")]) == 0
    assert "different proposition: 'Close the ring road'" in capsys.readouterr().err


def damaged(run, name, change):
    data = read(run / name)
    change(data)
    (run / name).write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("name, change, message", [
    ("agents.json", lambda d: d.clear(), "has no agents"),
    ("agents.json", lambda d: d.pop(0), "ids must run 0, 1, 2"),
    ("agents.json", lambda d: d[3].pop("segment"), "3.segment"),
    ("agents.json", lambda d: d[0].update(activity="often"), "0.activity"),
    ("world.json", lambda d: d.pop("segments"), "segments"),
    ("scenario.json", lambda d: d.pop("random_seed"), "random_seed"),
    ("scenario.json", lambda d: d.update(graph_seed="7"), "graph_seed"),
])
def test_damaged_run_folder_is_named(made, name, change, message):
    _, run = made
    damaged(run, name, change)
    with pytest.raises(RunDataError, match=message):
        load_public(run)


@pytest.mark.parametrize("command", ["run", "compare"])
def test_bad_public_stops_before_anything_is_written(made, tmp_path, capsys, command):
    f, run = made
    out = tmp_path / "o"
    for bad in (str(tmp_path / "nowhere"), "", str(tmp_path / "first"), str(f)):
        assert main([command, str(f), "--mock", "--public", bad, "--out", str(out)]) == 2
        assert "--public" in capsys.readouterr().err
        assert not out.exists()


def test_audience_must_exist_in_the_reused_public(made, tmp_path, capsys):
    f, run = made
    f.write_text(YAML.replace("Students", "Drivers").replace(
        "text: first message", "text: first message, audience: Drivers"), encoding="utf-8")
    assert main(["run", str(f), "--mock", "--public", str(run), "--out", str(tmp_path / "o")]) == 2
    assert "'Drivers' is not in the reused public" in capsys.readouterr().err
