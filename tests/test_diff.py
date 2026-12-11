"""zerkalo diff: two finished runs side by side."""

import json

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
