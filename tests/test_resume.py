"""--resume: finish a stopped compare or sweep without paying for the finished runs again."""

import json

import pytest

from zerkalo import cli, compare as compare_mod, sweep as sweep_mod
from zerkalo.cli import main
from zerkalo.llm import MockLLM, ZerkaloLLMError
from zerkalo.schemas import AgentAction, ForecastReport, PersonaBatch, WorldModel
from zerkalo.simulation import Simulation

YAML = """name: x
proposition: Close the ring road
n_agents: 40
n_llm_agents: 5
rounds: 3
premise: {label: a, text: first message, inject_round: 1}
variants:
  - {label: b, text: second message, inject_round: 1}
"""
SWEEP = ["--param", "reach", "--values", "0.1,0.2,0.3"]


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "make_llm", lambda *a, **k: MockLLM())
    f = tmp_path / "s.yaml"
    f.write_text(YAML, encoding="utf-8")
    return f


@pytest.fixture
def asked(monkeypatch):
    """The schema of every model call made."""
    calls = []
    real = MockLLM.structured

    async def spy(self, system, prompt, schema, **kw):
        calls.append(schema)
        return await real(self, system, prompt, schema, **kw)

    monkeypatch.setattr(MockLLM, "structured", spy)
    return calls


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def only_folder(base):
    (folder,) = base.iterdir()
    return folder


def stopped(monkeypatch, module, argv, out, finished: int):
    """Run ``argv`` into ``out``, failing after ``finished`` simulations; return the folder it made."""
    real, count = module.run_seeds, [0]

    async def limited(*a, **k):
        if count[0] == finished:
            raise ZerkaloLLMError("quota")
        count[0] += 1
        return await real(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(module, "run_seeds", limited)
        assert main([*argv, "--out", str(out)]) == 1
    return only_folder(out)


@pytest.mark.parametrize("seeds", [[], ["--seeds", "2"]])
@pytest.mark.parametrize("finished", [1, 2])
def test_resumed_compare_matches_an_uninterrupted_one(scenario, tmp_path, monkeypatch, asked, capsys,
                                                      finished, seeds):
    argv = ["compare", str(scenario), *seeds]
    assert main([*argv, "--out", str(tmp_path / "whole")]) == 0
    whole = only_folder(tmp_path / "whole")
    folder = stopped(monkeypatch, compare_mod, argv, tmp_path / "part", finished)
    assert f"--resume {folder}" in capsys.readouterr().err
    asked.clear()
    assert main([*argv, "--resume", str(folder)]) == 0
    assert read(folder / "comparison.json") == read(whole / "comparison.json")
    assert (folder / "comparison.md").read_bytes() == (whole / "comparison.md").read_bytes()
    assert WorldModel not in asked and PersonaBatch not in asked
    assert f"keeping {finished} finished run(s)" in capsys.readouterr().out


def test_resuming_a_finished_compare_costs_nothing_and_runs_an_added_variant(scenario, tmp_path, asked, capsys):
    argv = ["compare", str(scenario)]
    assert main([*argv, "--out", str(tmp_path / "o")]) == 0
    folder = only_folder(tmp_path / "o")
    before = read(folder / "comparison.json")
    asked.clear()
    assert main([*argv, "--resume", str(folder)]) == 0
    assert asked == [] and read(folder / "comparison.json") == before
    assert "nothing left to run" in capsys.readouterr().out

    scenario.write_text(YAML + "  - {label: c, text: third message, inject_round: 1}\n", encoding="utf-8")
    assert main([*argv, "--resume", str(folder)]) == 0
    assert asked and set(asked) == {AgentAction}
    assert {v["label"] for v in read(folder / "comparison.json")["variants"]} == {"baseline", "a", "b", "c"}
    assert "running 1 more" in capsys.readouterr().out


def test_resume_does_not_rewrite_reports_it_already_has(scenario, tmp_path, asked):
    argv = ["compare", str(scenario), "--report"]
    assert main([*argv, "--out", str(tmp_path / "o")]) == 0
    folder = only_folder(tmp_path / "o")
    (folder / "b" / "forecast.json").unlink()
    asked.clear()
    assert main([*argv, "--resume", str(folder)]) == 0
    assert asked == [ForecastReport]


def test_a_run_interrupted_while_saving_is_run_again(scenario, tmp_path, asked):
    argv = ["compare", str(scenario)]
    assert main([*argv, "--out", str(tmp_path / "o")]) == 0
    folder = only_folder(tmp_path / "o")
    before = (folder / "b" / "posts.jsonl").read_bytes()
    (folder / "b" / "posts.jsonl").unlink()  # written last
    asked.clear()
    assert main([*argv, "--resume", str(folder)]) == 0
    assert asked and (folder / "b" / "posts.jsonl").read_bytes() == before


@pytest.mark.parametrize("finished", [1, 3])
def test_resumed_sweep_matches_an_uninterrupted_one(scenario, tmp_path, monkeypatch, asked, capsys, finished):
    argv = ["sweep", str(scenario), *SWEEP]
    assert main([*argv, "--out", str(tmp_path / "whole")]) == 0
    whole = only_folder(tmp_path / "whole")
    folder = stopped(monkeypatch, sweep_mod, argv, tmp_path / "part", finished)
    assert f"--resume {folder}" in capsys.readouterr().err
    asked.clear()
    assert main([*argv, "--resume", str(folder)]) == 0
    assert read(folder / "sweep.json") == read(whole / "sweep.json")
    assert WorldModel not in asked and PersonaBatch not in asked


def test_stopping_again_during_a_resume_keeps_every_finished_point(scenario, tmp_path, monkeypatch):
    argv = ["sweep", str(scenario), *SWEEP]
    assert main([*argv, "--out", str(tmp_path / "o")]) == 0
    folder = only_folder(tmp_path / "o")
    (folder / "reach-0.2" / "posts.jsonl").unlink()

    async def fail(*a, **k):
        raise ZerkaloLLMError("quota")

    monkeypatch.setattr(sweep_mod, "run_seeds", fail)
    assert main([*argv, "--resume", str(folder)]) == 1
    data = read(folder / "sweep.json")
    assert [p["value"] for p in data["points"]] == [0.1, 0.3] and data["missing"] == [0.2]


@pytest.mark.parametrize("old, new, extra, message", [
    ("rounds: 3", "rounds: 4", [], "rounds was 3, is now 4"),
    ("ring road", "metro fare", [], "proposition was"),
    ("first message", "edited message", [], "different premise"),
    ("name: x", "name: x", ["--rounds", "2"], "rounds was 3, is now 2"),
])
def test_a_changed_experiment_is_not_resumed(scenario, tmp_path, asked, capsys, old, new, extra, message):
    assert main(["compare", str(scenario), "--out", str(tmp_path / "o")]) == 0
    folder = only_folder(tmp_path / "o")
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    scenario.write_text(YAML.replace(old, new), encoding="utf-8")
    asked.clear()
    assert main(["compare", str(scenario), *extra, "--resume", str(folder)]) == 2
    assert message in capsys.readouterr().err
    assert asked == [] and {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before


def test_fewer_seeds_than_were_run_is_refused(scenario, tmp_path, asked, capsys):
    assert main(["compare", str(scenario), "--seeds", "3", "--out", str(tmp_path / "o")]) == 0
    folder = only_folder(tmp_path / "o")
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    asked.clear()
    assert main(["compare", str(scenario), "--seeds", "2", "--resume", str(folder)]) == 2
    assert "use --seeds 3" in capsys.readouterr().err
    assert asked == [] and {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before


def saved_runs(folder):
    """Every saved result in a compare or sweep folder, without the token counts."""
    out = {}
    for path in sorted(folder.rglob("*.json*")):
        text = path.read_text(encoding="utf-8")
        if path.name in ("summary.json", "replicates.json"):
            data = json.loads(text)
            for item in data if isinstance(data, list) else [data]:
                item.pop("usage")
            text = json.dumps(data, sort_keys=True)
        out[path.relative_to(folder).as_posix()] = text
    return out


@pytest.mark.parametrize("command, first", [(["compare"], 1), (["compare"], 2), (["sweep", *SWEEP], 1)])
def test_raising_seeds_on_resume_runs_only_the_new_ones(scenario, tmp_path, asked, capsys, command, first):
    argv = [command[0], str(scenario), *command[1:]]
    assert main([*argv, "--seeds", "3", "--out", str(tmp_path / "whole")]) == 0
    whole = only_folder(tmp_path / "whole")
    all_calls = asked.count(AgentAction)
    asked.clear()
    assert main([*argv, "--seeds", str(first), "--out", str(tmp_path / "part")]) == 0
    folder = only_folder(tmp_path / "part")
    first_calls = asked.count(AgentAction)
    asked.clear()
    capsys.readouterr()
    assert main([*argv, "--seeds", "3", "--resume", str(folder)]) == 0
    assert "adding seeds to" in capsys.readouterr().out
    assert set(asked) == {AgentAction} and len(asked) == all_calls - first_calls
    assert saved_runs(folder) == saved_runs(whole)


def stop_on_call(monkeypatch, n: int):
    """Raise Ctrl+C when the n-th simulation (counting every seed) is about to start."""
    real, count = Simulation.run, [0]

    async def limited(self, *a, **k):
        count[0] += 1
        if count[0] == n:
            raise KeyboardInterrupt
        return await real(self, *a, **k)

    monkeypatch.setattr(Simulation, "run", limited)


@pytest.mark.parametrize("command, stop_at", [(["compare"], 3), (["compare"], 5), (["sweep", *SWEEP], 3),
                                              (["sweep", *SWEEP], 9)])
def test_seeds_finished_before_a_stop_are_not_paid_for_twice(scenario, tmp_path, monkeypatch, asked, command,
                                                             stop_at):
    argv = [command[0], str(scenario), *command[1:], "--seeds", "3"]
    assert main([*argv, "--out", str(tmp_path / "whole")]) == 0
    whole = only_folder(tmp_path / "whole")
    all_calls = asked.count(AgentAction)
    asked.clear()
    with monkeypatch.context() as m:
        stop_on_call(m, stop_at)
        assert main([*argv, "--out", str(tmp_path / "part")]) == 130
    folder = only_folder(tmp_path / "part")
    assert main([*argv, "--resume", str(folder)]) == 0
    assert asked.count(AgentAction) == all_calls
    assert saved_runs(folder) == saved_runs(whole)


def test_a_variant_short_of_seeds_is_left_out_of_the_partial_table(scenario, tmp_path, monkeypatch):
    argv = ["compare", str(scenario), "--seeds", "3"]
    stop_on_call(monkeypatch, 5)  # the baseline's three seeds, then one of variant a
    assert main([*argv, "--out", str(tmp_path / "o")]) == 130
    folder = only_folder(tmp_path / "o")
    data = read(folder / "comparison.json")
    assert [v["label"] for v in data["variants"]] == ["baseline"] and data["missing"] == ["a", "b"]
    assert read(folder / "a" / "summary.json").get("ensemble") is None  # one seed: saved as a single run


def test_stopped_run_keeps_the_seeds_that_finished(scenario, tmp_path, monkeypatch, capsys):
    stop_on_call(monkeypatch, 3)
    assert main(["run", str(scenario), "--seeds", "4", "--out", str(tmp_path / "o")]) == 130
    folder = only_folder(tmp_path / "o")
    assert read(folder / "summary.json")["ensemble"]["seeds"] == 2
    assert len(read(folder / "replicates.json")) == 2
    err = capsys.readouterr().err
    assert "2 of 4 seeds" in err and f"zerkalo report {folder}" in err
    assert main(["report", str(folder), "--mock"]) == 0


def test_resume_does_not_keep_a_report_once_seeds_were_added(scenario, tmp_path, asked):
    argv = ["compare", str(scenario), "--report"]
    assert main([*argv, "--out", str(tmp_path / "o")]) == 0
    folder = only_folder(tmp_path / "o")
    asked.clear()
    assert main([*argv, "--seeds", "2", "--resume", str(folder)]) == 0
    assert asked.count(ForecastReport) == 3


def test_resume_refuses_the_wrong_folder(scenario, tmp_path, capsys):
    assert main(["sweep", str(scenario), *SWEEP, "--out", str(tmp_path / "o")]) == 0
    swept = only_folder(tmp_path / "o")
    (tmp_path / "empty").mkdir()
    for argv, message in [
        (["compare", str(scenario), "--resume", str(swept)], "holds sweep.md"),
        (["compare", str(scenario), "--resume", str(tmp_path / "empty")], "nothing to resume"),
        (["compare", str(scenario), "--resume", str(tmp_path / "nowhere")], "needs a folder"),
        (["compare", str(scenario), "--resume", ""], "needs a folder"),
        (["sweep", str(scenario), *SWEEP, "--resume", str(swept), "--out", str(tmp_path / "x")], "drop --out"),
    ]:
        assert main(argv) == 2, argv
        assert message in capsys.readouterr().err
    assert not (tmp_path / "x").exists()


def test_resume_and_public_cannot_be_combined(scenario, capsys):
    with pytest.raises(SystemExit):
        main(["compare", str(scenario), "--resume", "a", "--public", "b"])
    assert "not allowed with" in capsys.readouterr().err


def test_damaged_finished_run_is_named(scenario, tmp_path, capsys):
    assert main(["compare", str(scenario), "--out", str(tmp_path / "o")]) == 0
    folder = only_folder(tmp_path / "o")
    (folder / "a" / "agents.json").write_text('[{"id": 0}]', encoding="utf-8")
    assert main(["compare", str(scenario), "--resume", str(folder)]) == 2
    assert "is damaged" in capsys.readouterr().err


@pytest.mark.parametrize("damage", ["people", "world", "graph"])
def test_finished_runs_on_different_publics_are_not_resumed(scenario, tmp_path, asked, capsys, damage):
    assert main(["compare", str(scenario), "--out", str(tmp_path / "o")]) == 0
    folder = only_folder(tmp_path / "o")
    if damage == "people":
        path = folder / "b" / "agents.json"
        agents = read(path)
        agents[0]["bio"] = "someone else entirely"
        path.write_text(json.dumps(agents), encoding="utf-8")
    elif damage == "world":
        path = folder / "b" / "world.json"
        world = read(path)
        world["summary"] = world["summary"] + " (another world)"
        path.write_text(json.dumps(world), encoding="utf-8")
    else:
        path = folder / "b" / "scenario.json"
        saved = read(path)
        saved["graph_seed"] = saved["random_seed"] + 1
        path.write_text(json.dumps(saved), encoding="utf-8")
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    asked.clear()
    assert main(["compare", str(scenario), "--resume", str(folder)]) == 2
    assert "different publics" in capsys.readouterr().err
    assert asked == [] and {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before


def test_runs_on_the_same_public_still_resume_after_the_simulation_moved_their_stances(scenario, tmp_path, asked):
    """Saved agents.json holds each person's end-of-run stance and memory; only the start must match."""
    assert main(["compare", str(scenario), "--out", str(tmp_path / "o")]) == 0
    folder = only_folder(tmp_path / "o")
    asked.clear()
    assert main(["compare", str(scenario), "--resume", str(folder)]) == 0
    assert asked == []
