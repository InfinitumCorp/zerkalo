"""A single run stopped between rounds keeps the rounds that finished."""

import asyncio
import json

import pytest

from zerkalo import cli
from zerkalo.cli import main
from zerkalo.llm import MockLLM, ZerkaloLLMError
from zerkalo.simulation import Simulation

YAML = ("name: x\nproposition: y\nn_agents: 40\nn_llm_agents: 6\nrounds: 5\nactive_fraction: 1.0\n"
        "premise:\n  label: a\n  text: first\n  inject_round: 2\n")


def stop_in_round(monkeypatch, stop_round: int, error: BaseException):
    """Raise ``error`` from an agent decision once ``stop_round`` is under way."""
    real_snapshot, real_decide = Simulation._snapshot, Simulation._llm_decide
    finished = [0]

    def snapshot(self, r, *a):
        finished[0] = r
        return real_snapshot(self, r, *a)

    async def decide(self, *a):
        if finished[0] == stop_round - 1:
            raise error
        return await real_decide(self, *a)

    monkeypatch.setattr(Simulation, "_snapshot", snapshot)
    monkeypatch.setattr(Simulation, "_llm_decide", decide)


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "make_llm", lambda *a, **k: MockLLM())
    f = tmp_path / "s.yaml"
    f.write_text(YAML, encoding="utf-8")
    return str(f)


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("error, code", [(KeyboardInterrupt(), 130), (OSError(28, "No space left"), 1)])
def test_stopped_run_saves_the_finished_rounds(scenario, tmp_path, monkeypatch, capsys, error, code):
    stop_in_round(monkeypatch, 4, error)
    assert main(["run", scenario, "--out", str(tmp_path / "o")]) == code
    (out,) = (tmp_path / "o").iterdir()
    s = read(out, "summary.json")
    assert s["rounds"] == 3 and s["stopped_early"] == {"planned_rounds": 5}
    assert [t["round"] for t in read(out, "timeline.json")] == [0, 1, 2, 3]
    rounds = [json.loads(line)["round"] for line in (out / "posts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rounds and max(rounds) <= 3
    err = capsys.readouterr().err
    assert "3 of 5 rounds" in err and "zerkalo report" in err and "not been released" not in err


def test_the_saved_rounds_match_a_run_of_that_length(scenario, tmp_path, monkeypatch):
    """Nothing of the interrupted round leaks into what is saved."""
    assert main(["run", scenario, "--rounds", "3", "--out", str(tmp_path / "short")]) == 0
    stop_in_round(monkeypatch, 4, KeyboardInterrupt())
    assert main(["run", scenario, "--out", str(tmp_path / "stopped")]) == 130
    (short,), (stopped,) = (tmp_path / "short").iterdir(), (tmp_path / "stopped").iterdir()
    for name in ("timeline.json", "agents.json"):
        assert read(short, name) == read(stopped, name)
    assert (short / "posts.jsonl").read_text(encoding="utf-8") == (stopped / "posts.jsonl").read_text(encoding="utf-8")
    a, b = read(short, "summary.json"), read(stopped, "summary.json")
    assert a["spread"] == b["spread"] and a["llm_decisions"] == b["llm_decisions"]
    assert "stopped_early" not in a


def test_stopped_before_the_premise_says_so(scenario, tmp_path, monkeypatch, capsys):
    stop_in_round(monkeypatch, 2, KeyboardInterrupt())
    assert main(["run", scenario, "--out", str(tmp_path / "o")]) == 130
    assert "had not been released" in capsys.readouterr().err
    (out,) = (tmp_path / "o").iterdir()
    assert (out / "posts.jsonl").is_file()


def test_nothing_is_saved_before_the_first_round_finishes(scenario, tmp_path, monkeypatch, capsys):
    stop_in_round(monkeypatch, 1, KeyboardInterrupt())
    assert main(["run", scenario, "--out", str(tmp_path / "o")]) == 130
    assert list((tmp_path / "o").iterdir()) == []
    assert "stopped early" not in capsys.readouterr().err


def test_a_dead_model_leaves_no_rule_only_run(scenario, tmp_path, monkeypatch):
    async def fail(self, *a):
        raise ZerkaloLLMError("no such model")

    monkeypatch.setattr(Simulation, "_llm_decide", fail)
    # enough LLM agents to reach the number of unanswered calls at which a run gives up
    (tmp_path / "s.yaml").write_text(YAML.replace("n_llm_agents: 6", "n_llm_agents: 30"), encoding="utf-8")
    assert main(["run", scenario, "--out", str(tmp_path / "o")]) == 1
    assert list((tmp_path / "o").iterdir()) == []


def test_compare_does_not_keep_a_short_variant(scenario, tmp_path, monkeypatch):
    stop_in_round(monkeypatch, 4, asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        main(["compare", scenario, "--out", str(tmp_path / "o")])
    assert not list((tmp_path / "o").rglob("summary.json"))


def test_report_runs_and_diff_say_it_was_stopped(scenario, tmp_path, monkeypatch, capsys):
    assert main(["run", scenario, "--out", str(tmp_path / "o")]) == 0
    (whole,) = (tmp_path / "o").iterdir()
    stop_in_round(monkeypatch, 4, KeyboardInterrupt())
    assert main(["run", scenario, "--out", str(tmp_path / "o")]) == 130
    (part,) = [d for d in (tmp_path / "o").iterdir() if d != whole]
    monkeypatch.undo()
    monkeypatch.setattr(cli, "make_llm", lambda *a, **k: MockLLM())
    capsys.readouterr()

    assert main(["report", str(part), "--mock"]) == 0
    assert "stopped before its 5 rounds" in capsys.readouterr().err
    assert (part / "report.html").is_file()
    assert main(["runs", str(tmp_path / "o")]) == 0
    assert "stopped after round 3 of 5" in capsys.readouterr().out
    assert main(["diff", str(whole), str(part)]) == 0
    assert "Run B was stopped early" in capsys.readouterr().out
    assert main(["report", str(whole), "--mock"]) == 0
    assert "stopped before" not in capsys.readouterr().err


@pytest.mark.parametrize("failing_round, rounds", [(3, 3), (5, 5)])
def test_a_failing_progress_display_keeps_the_finished_rounds(scenario, tmp_path, monkeypatch, capsys,
                                                              failing_round, rounds):
    """`zerkalo run … | head` closes the pipe: printing a finished round raises after it was paid for."""
    def progress(snap):
        if snap["round"] == failing_round:
            raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(cli, "_progress", progress)
    assert main(["run", scenario, "--out", str(tmp_path / "o")]) == 1
    (out,) = (tmp_path / "o").iterdir()
    s = read(out, "summary.json")
    assert s["rounds"] == rounds
    # after the last round nothing is missing, so the run is not marked as stopped early
    assert s.get("stopped_early") == ({"planned_rounds": 5} if rounds < 5 else None)
    assert [t["round"] for t in read(out, "timeline.json")] == list(range(rounds + 1))
    assert f"{rounds} of 5 rounds" in capsys.readouterr().err
