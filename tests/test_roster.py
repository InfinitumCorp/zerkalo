import json

import pytest

from zerkalo.cli import main
from zerkalo.roster import load_roster, select


def agent(i, segment="Drivers", start=0.0, end=0.0, influence=0.0, llm=False, name=None):
    return {"id": i, "name": name or f"P{i}", "age": 30, "occupation": "x", "city": "y", "segment": segment,
            "initial_stance": start, "stance": end, "influence": influence, "is_llm": llm}


PEOPLE = [
    agent(0, "Drivers & commuters", 0.0, 0.1, 0.9, llm=True),
    agent(1, "Parents", 0.5, -0.5, 0.1),
    agent(2, "Parents", 0.0, 0.8, 0.5, llm=True),
    agent(3, "Drivers", -0.9, -0.9, 0.5),
]


def ids(rows):
    return [a["id"] for a in rows]


@pytest.mark.parametrize("sort,expected", [
    ("moved", [1, 2, 0, 3]),
    ("influence", [0, 2, 3, 1]),
    ("support", [2, 0, 1, 3]),
    ("oppose", [3, 1, 0, 2]),
])
def test_sorts(sort, expected):
    assert ids(select(PEOPLE, sort)) == expected


def test_filters_and_limit():
    assert ids(select(PEOPLE, segment="parents")) == [1, 2]
    assert ids(select(PEOPLE, segment="commut")) == [0]
    assert ids(select(PEOPLE, segment="drivers")) == [3]  # an exact name beats a partial match
    assert ids(select(PEOPLE, llm_only=True)) == [2, 0]
    assert ids(select(PEOPLE, limit=1)) == [1]
    with pytest.raises(ValueError, match="have: Drivers, Drivers & commuters, Parents"):
        select(PEOPLE, segment="pensioners")


def write(tmp_path, people):
    (tmp_path / "agents.json").write_text(json.dumps(people), encoding="utf-8")
    return str(tmp_path)


def test_cli_lists_and_suggests_an_interview(tmp_path, capsys):
    people = [*PEOPLE, agent(4, "Parents", 0, 0, name="Two\nLines")]
    assert main(["agents", write(tmp_path, people), "--limit", "10"]) == 0
    out = capsys.readouterr().out
    assert "--agent 1" in out and "5 of 5 agents" in out and "Two Lines" in out


def test_cli_unknown_segment_and_missing_run(tmp_path, capsys):
    assert main(["agents", write(tmp_path, PEOPLE), "--segment", "zzz"]) == 2
    assert "no segment matching" in capsys.readouterr().err
    assert main(["agents", str(tmp_path / "nope")]) == 2
    assert "run folder not found" in capsys.readouterr().err
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["agents", str(empty)]) == 2
    assert "agents.json" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [[1], [{"id": 1}], [agent(1) | {"stance": "high"}], [agent(1) | {"id": True}], {}])
def test_damaged_agents_file_is_a_clear_error(bad, tmp_path, capsys):
    assert main(["agents", write(tmp_path, bad)]) == 2
    assert "run data error" in capsys.readouterr().err


def test_missing_influence_counts_as_zero(tmp_path):
    a = agent(0)
    del a["influence"]
    write(tmp_path, [a])
    assert load_roster(tmp_path)[0]["influence"] == 0.0


def test_works_on_a_real_run(tmp_path, capsys):
    from pathlib import Path

    example = Path(__file__).parents[1] / "examples" / "weekend-pedestrian" / "scenario.yaml"
    assert main(["run", str(example), "--mock", "--rounds", "3", "--out", str(tmp_path)]) == 0
    folder = next(tmp_path.iterdir())
    capsys.readouterr()
    assert main(["agents", str(folder), "--llm-only", "--limit", "5"]) == 0
    assert capsys.readouterr().out.count(" LLM") == 5


def log(tmp_path, *entries):
    with open(tmp_path / "interviews.jsonl", "w", encoding="utf-8") as f:
        for e in entries:
            f.write((e if isinstance(e, str) else json.dumps(e)) + "\n")


def test_agents_marks_who_was_interviewed(tmp_path, capsys):
    run = write(tmp_path, PEOPLE)
    log(tmp_path, {"agent": 1, "question": "q", "answer": "a"}, {"agent": 1, "question": "q2", "answer": "b"},
        {"agent": 2, "question": "q", "answer": "c", "mock": True}, {"agent": 99, "question": "q", "answer": "x"},
        {"agent": 3, "question": "q", "answer": "  "}, '{"torn')
    assert main(["agents", run]) == 0
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert lines[0].endswith("asked")
    row = {int(l.split()[0]): l for l in lines[1:5]}
    assert row[1].endswith(" 2") and row[2].endswith(" 1") and row[0].endswith("-") and row[3].endswith("-")
    assert "--agent 1 --continue" in captured.out and "2 already interviewed" in captured.out
    assert "1 damaged line" in captured.err

    assert main(["agents", run, "--new"]) == 0
    out = capsys.readouterr().out
    assert [int(l.split()[0]) for l in out.splitlines()[1:3]] == [0, 3]
    assert "2 of 4 agents" in out and "--agent 0\n" in out + "\n" and "--continue" not in out


def test_agents_without_interviews_keeps_the_plain_list(tmp_path, capsys):
    run = write(tmp_path, PEOPLE)
    assert main(["agents", run, "--new"]) == 0
    out = capsys.readouterr().out
    assert "asked" not in out and "4 of 4 agents" in out and "already interviewed" not in out
    log(tmp_path, *({"agent": i, "question": "q", "answer": "a"} for i in range(4)))
    assert main(["agents", run, "--new"]) == 0
    assert "no agents match who have not been interviewed yet" in capsys.readouterr().out


def test_agents_json_lists_records_for_scripts(tmp_path, capsys):
    run = write(tmp_path, PEOPLE)
    log(tmp_path, {"agent": 1, "question": "q", "answer": "a"}, '{"torn')
    assert main(["agents", run, "--json", "--limit", "2"]) == 0
    captured = capsys.readouterr()
    rows = json.loads(captured.out)
    assert [r["id"] for r in rows] == [1, 2]
    assert rows[0] == {"id": 1, "name": "P1", "segment": "Parents", "initial_stance": 0.5, "stance": -0.5,
                       "moved": -1.0, "influence": 0.1, "persona": "crowd", "asked": 1}
    assert rows[1]["persona"] == "llm" and rows[1]["asked"] == 0
    assert "damaged line" in captured.err  # notes stay off stdout, so the JSON still parses

    assert main(["agents", run, "--json", "--new", "--segment", "parents"]) == 0
    assert [r["id"] for r in json.loads(capsys.readouterr().out)] == [2]
    log(tmp_path, *({"agent": i, "question": "q", "answer": "a"} for i in (1, 2)))
    assert main(["agents", run, "--json", "--new", "--segment", "parents"]) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_agents_new_on_a_fully_interviewed_segment_is_not_an_unknown_segment(tmp_path, capsys):
    run = write(tmp_path, PEOPLE)
    log(tmp_path, *({"agent": i, "question": "q", "answer": "a"} for i in (1, 2)))
    assert main(["agents", run, "--new", "--segment", "parents"]) == 0
    captured = capsys.readouterr()
    assert "no agents match who have not been interviewed yet" in captured.out and "no segment" not in captured.err
    assert main(["agents", run, "--new", "--segment", "zzz"]) == 2
    assert "no segment matching" in capsys.readouterr().err
