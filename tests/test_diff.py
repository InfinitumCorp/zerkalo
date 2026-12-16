"""zerkalo diff: two finished runs side by side."""

import json
import shutil

import pytest

from zerkalo.cli import main
from zerkalo.diff import diff, load_run

YAML = """name: x
proposition: Close the ring road
n_agents: 80
n_llm_agents: 8
rounds: 4
segments:
  - {name: Students, share: 0.5}
  - {name: Pensioners, share: 0.5}
premise: {label: a, text: first message, inject_round: 1, reach: 0.3}
variants:
  - {label: b, text: second message, inject_round: 1, reach: 0.9, stance: -0.9}
"""


@pytest.fixture(scope="module")
def compared(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("diff")
    f = tmp / "s.yaml"
    f.write_text(YAML, encoding="utf-8")
    assert main(["compare", str(f), "--mock", "--out", str(tmp / "c")]) == 0
    (folder,) = (tmp / "c").iterdir()
    return f, folder


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_differences_are_b_minus_a(compared):
    _, folder = compared
    a, b = load_run(folder / "a"), load_run(folder / "b")
    d = diff(a, b)
    assert d["same_public"] and d["warnings"] == []
    assert d["a"]["support"] == read(folder / "a" / "summary.json")["final_support"]
    assert d["b"]["premise"]["label"] == "b"
    for s in d["segments"]:
        assert s["difference"] == pytest.approx(s["b"] - s["a"], abs=1e-4)


def test_people_are_the_ones_supporting_after_only_one_run(compared):
    _, folder = compared
    d = diff(load_run(folder / "a"), load_run(folder / "b"))
    a = {p["id"]: p["stance"] for p in read(folder / "a" / "agents.json")}
    b = {p["id"]: p["stance"] for p in read(folder / "b" / "agents.json")}
    only_a = [i for i in a if a[i] > 0.2 and not b[i] > 0.2]
    only_b = [i for i in a if b[i] > 0.2 and not a[i] > 0.2]
    assert d["people"]["only_a"]["count"] == len(only_a) > 0  # b pushes the other way, hard
    assert d["people"]["only_b"]["count"] == len(only_b)
    top = d["people"]["only_a"]["top"]
    assert len(top) == min(5, len(only_a)) and all(p["id"] in only_a for p in top)
    gaps = [abs(p["b"] - p["a"]) for p in top]
    assert gaps == sorted(gaps, reverse=True)


def test_a_run_against_itself_differs_nowhere(compared):
    _, folder = compared
    d = diff(load_run(folder / "a"), load_run(folder / "a"))
    assert d["people"]["only_a"]["count"] == d["people"]["only_b"]["count"] == 0
    assert all(s["difference"] == 0 for s in d["segments"])


def test_cli_prints_tables_and_json(compared, capsys):
    _, folder = compared
    assert main(["diff", str(folder / "baseline"), str(folder / "b")]) == 0
    out = capsys.readouterr().out
    assert "baseline (no premise)" in out and "b: second message" in out
    assert "| Support |" in out and "| Students |" in out and "Support it after A but not after B" in out
    assert "warning" not in out
    assert main(["diff", str(folder / "a"), str(folder / "b"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["same_public"] is True


def test_different_people_are_not_compared_one_by_one(compared, tmp_path, capsys):
    f, folder = compared
    other = tmp_path / "other.yaml"
    other.write_text(YAML.replace("n_agents: 80", "n_agents: 50").replace("rounds: 4", "rounds: 3")
                     .replace("Close the ring road", "Open the ring road"), encoding="utf-8")
    assert main(["run", str(other), "--mock", "--out", str(tmp_path / "o")]) == 0
    (run,) = (tmp_path / "o").iterdir()
    d = diff(load_run(folder / "a"), load_run(run))
    assert not d["same_public"] and "people" not in d
    text = " ".join(d["warnings"])
    assert "different people" in text and "different propositions" in text and "(4 and 3)" in text
    capsys.readouterr()
    assert main(["diff", str(folder / "a"), str(run)]) == 0
    assert "warning: The runs used different people" in capsys.readouterr().out


def test_missing_and_damaged_runs_are_named(compared, tmp_path, capsys):
    _, folder = compared
    good = str(folder / "a")
    assert main(["diff", good, str(tmp_path / "nope")]) == 2
    assert "run folder not found" in capsys.readouterr().err
    # a compare folder holds runs, it is not one
    assert main(["diff", str(folder), good]) == 2
    assert "pass one of its variant runs" in capsys.readouterr().err
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "summary.json").write_text("{}", encoding="utf-8")
    assert main(["diff", good, str(broken)]) == 2
    assert "run data error" in capsys.readouterr().err


def _with(run, agent_model=None, **summary):
    return {**run, "agent_model": agent_model or run["agent_model"], "summary": {**run["summary"], **summary}}


def _model_warnings(a, b):
    return [w for w in diff(a, b)["warnings"] if "model" in w and "rule model" not in w]


def test_warns_when_different_backends_answered(compared):
    _, folder = compared
    run = load_run(folder / "a")
    a = _with(run, mock=False, answered_by={"claude": 40, "google": 2})
    b = _with(run, mock=False, answered_by={"google": 40})
    (warning,) = _model_warnings(a, b)
    assert "A: claude, B: google" in warning
    # a few calls failing over to another backend do not make it a different model
    assert _model_warnings(a, _with(run, mock=False, answered_by={"claude": 40})) == []


def test_warns_when_the_agent_model_differs(compared):
    _, folder = compared
    run = load_run(folder / "a")
    assert run["agent_model"] == "claude-opus-5-5"
    claude = {"mock": False, "answered_by": {"claude": 40}}
    (warning,) = _model_warnings(_with(run, **claude), _with(run, "claude-haiku-4-5", **claude))
    assert "A: claude-opus-5-5, B: claude-haiku-4-5" in warning
    # Google picks its own model, so the scenario's name says nothing about what ran
    google = {"mock": False, "answered_by": {"google": 40}}
    assert _model_warnings(_with(run, **google), _with(run, "claude-haiku-4-5", **google)) == []
    # nobody asks a model for decisions in a rule-only run
    rules = {**claude, "llm_agents": 0}
    assert _model_warnings(_with(run, **rules), _with(run, "claude-haiku-4-5", **rules)) == []


def test_a_run_without_a_readable_scenario_still_diffs(compared, tmp_path):
    _, folder = compared
    copy = shutil.copytree(folder / "a", tmp_path / "a")
    (copy / "scenario.json").unlink()
    assert load_run(copy)["agent_model"] is None
    assert diff(load_run(copy), load_run(folder / "a"))["warnings"] == []


def test_means_over_different_numbers_of_seeds_are_warned_about(compared):
    _, folder = compared
    run = load_run(folder / "a")

    def seeds(n):
        ensemble = {"seeds": n, "final_support_mean": 0.5}
        return {**run, "summary": {**run["summary"], "ensemble": ensemble}}

    (warning,) = diff(seeds(3), seeds(5))["warnings"]
    assert "3 and 5" in warning and "mean of seeds" in warning
    assert diff(seeds(3), seeds(3))["warnings"] == []
    # With one run on a single seed there is no "mean of seeds" row to mislead.
    assert diff(seeds(3), run)["warnings"] == []


@pytest.mark.parametrize("bad", ["1" + "0" * 400, "NaN", "Infinity", '"high"'])
def test_an_unusable_optional_number_is_left_out(compared, tmp_path, capsys, bad):
    _, folder = compared
    run = shutil.copytree(folder / "a", tmp_path / "a")
    summary = read(run / "summary.json")
    summary["final_polarization"] = "@"
    summary["spread"]["sharers"] = "@"
    summary["ensemble"] = {"final_support_mean": "@", "seeds": "@"}
    (run / "summary.json").write_text(json.dumps(summary).replace('"@"', bad), encoding="utf-8")

    assert main(["diff", str(run), str(folder / "b")]) == 0
    assert "| Polarization |" not in capsys.readouterr().out

    def reject(constant):
        raise AssertionError(f"{constant} is not valid JSON")

    assert main(["diff", str(run), str(folder / "b"), "--json"]) == 0
    a = json.loads(capsys.readouterr().out, parse_constant=reject)["a"]
    assert [a[k] for k in ("polarization", "sharers", "support_mean", "seeds")] == [None] * 4
