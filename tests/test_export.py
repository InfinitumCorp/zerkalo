"""zerkalo export: a run as CSV."""

import asyncio
import csv
import json

import pytest

from zerkalo.cli import main
from zerkalo.config import load_scenario
from zerkalo.export import export_run, to_csv
from zerkalo.llm import MockLLM
from zerkalo.simulation import Simulation

EXAMPLE = "examples/weekend-pedestrian/scenario.yaml"


@pytest.fixture
def run_folder(tmp_path):
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds = 30, 4, 4
    return asyncio.run(Simulation(sc, MockLLM()).run()).save(tmp_path / "run")


def _read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_export_matches_the_run(run_folder):
    timeline, agents, posts = export_run(run_folder)
    assert len(_read(timeline)) == 5
    rows = _read(agents)
    saved = json.loads((run_folder / "agents.json").read_text(encoding="utf-8"))
    assert [r["name"] for r in rows] == [a["name"] for a in saved]
    assert float(rows[0]["change"]) == pytest.approx(saved[0]["stance"] - saved[0]["initial_stance"], abs=1e-4)
    assert len(_read(posts)) == len((run_folder / "posts.jsonl").read_text(encoding="utf-8").split("\n")) - 1
    assert any(k.startswith("mean: ") for k in _read(timeline)[0])


def test_formulas_are_neutralised_but_numbers_are_not():
    text = to_csv(("a", "b", "c", "d"), [{"a": "=HYPERLINK(1)", "b": "@x", "c": -0.5, "d": None}])
    assert text == "\ufeffa,b,c,d\n'=HYPERLINK(1),'@x,-0.5,\n"


def test_post_text_with_line_separator_stays_one_row(run_folder):
    post = {"id": 0, "round": 1, "author": 1, "text": "one\u2028two\nthree, \"four\""}
    (run_folder / "posts.jsonl").write_text(json.dumps(post, ensure_ascii=False) + "\n", encoding="utf-8")
    rows = _read(export_run(run_folder)[2])
    assert len(rows) == 1 and rows[0]["text"].startswith("one\u2028two")


def test_cli_export_to_another_folder(run_folder, tmp_path, capsys):
    assert main(["export", str(run_folder), "--out", str(tmp_path / "csv")]) == 0
    assert (tmp_path / "csv" / "posts.csv").is_file() and not (run_folder / "posts.csv").exists()
    assert "agents.csv" in capsys.readouterr().out


@pytest.mark.parametrize("name,content,message", [
    ("posts.jsonl", "{not json\n", "line 1 is not valid JSON"),
    ("posts.jsonl", "[1]\n", "line 1 must be a JSON object"),
    ("agents.json", "[{}]", "is missing"),
    ("timeline.json", "[]", "has no rounds"),
])
def test_cli_export_names_a_damaged_file_and_writes_nothing(run_folder, capsys, name, content, message):
    (run_folder / name).write_text(content, encoding="utf-8")
    assert main(["export", str(run_folder)]) == 2
    err = capsys.readouterr().err
    assert message in err and "Traceback" not in err
    assert not list(run_folder.glob("*.csv"))


def test_cli_export_missing_things(run_folder, tmp_path, capsys):
    assert main(["export", str(tmp_path / "nope")]) == 2
    (run_folder / "posts.jsonl").unlink()
    assert main(["export", str(run_folder)]) == 2
    assert "posts.jsonl" in capsys.readouterr().err
    assert main(["export", str(run_folder), "--out", " "]) == 2


def test_export_a_run_on_several_seeds_writes_a_row_per_seed(tmp_path):
    from zerkalo.ensemble import run_seeds
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds = 30, 4, 4
    folder = asyncio.run(run_seeds(Simulation(sc, MockLLM()), seeds=3)).save(tmp_path / "run")
    written = export_run(folder)
    assert [p.name for p in written] == ["timeline.csv", "agents.csv", "posts.csv", "seeds.csv"]
    rows = _read(folder / "seeds.csv")
    saved = json.loads((folder / "replicates.json").read_text(encoding="utf-8"))
    assert [int(r["seed"]) for r in rows] == [s["run_seed"] for s in saved]
    assert [float(r["final_support"]) for r in rows] == [s["final_support"] for s in saved]
    name = next(iter(saved[1]["segments"]))
    assert float(rows[1][f"final: {name}"]) == saved[1]["segments"][name]["final"]
    assert rows[0]["sharers"] == str(saved[0]["spread"]["sharers"])


def test_a_single_seed_run_has_no_seeds_csv(run_folder):
    assert "seeds.csv" not in [p.name for p in export_run(run_folder)]


def test_damaged_replicates_writes_nothing(run_folder, capsys):
    (run_folder / "replicates.json").write_text("[1]", encoding="utf-8")
    assert main(["export", str(run_folder)]) == 2
    assert "entry #0" in capsys.readouterr().err
    assert not list(run_folder.glob("*.csv"))
