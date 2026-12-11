"""zerkalo runs: one line per run, comparison and sweep."""

import json

from zerkalo.cli import main
from zerkalo.history import list_runs

YAML = """name: x
proposition: Close the ring road
n_agents: 20
n_llm_agents: 3
rounds: 3
premise: {label: a, text: first message, inject_round: 1}
variants:
  - {label: b, text: second message, inject_round: 1}
"""


def test_lists_each_kind_newest_first(tmp_path, capsys):
    f = tmp_path / "s.yaml"
    f.write_text(YAML, encoding="utf-8")
    out = tmp_path / "runs"
    assert main(["run", str(f), "--mock", "--seeds", "2", "--out", str(out)]) == 0
    assert main(["compare", str(f), "--mock", "--out", str(out)]) == 0
    assert main(["sweep", str(f), "--mock", "--param", "reach", "--values", "0.1,0.2", "--out", str(out)]) == 0

    entries = list_runs(out)
    assert [e["name"] for e in entries] == sorted((d.name for d in out.iterdir()), reverse=True)
    by_kind = {e["kind"]: e for e in entries}
    assert set(by_kind) == {"run", "compare", "sweep"}
    assert by_kind["run"]["about"].startswith("a: support ") and "of 2 seeds" in by_kind["run"]["about"]
    assert by_kind["compare"]["about"].startswith("3 variants, best ")
    assert by_kind["sweep"]["about"].startswith("reach over 2 value(s), best ")
    assert all(e["mock"] for e in entries)

    capsys.readouterr()
    assert main(["runs", str(out), "--limit", "2"]) == 0
    shown = capsys.readouterr().out
    assert "[mock]" in shown and "2 of 3 shown" in shown


def test_damaged_stopped_and_foreign_folders(tmp_path):
    (tmp_path / "damaged").mkdir()
    (tmp_path / "damaged" / "summary.json").write_text("{", encoding="utf-8")
    (tmp_path / "stopped" / "baseline").mkdir(parents=True)
    (tmp_path / "stopped" / "baseline" / "summary.json").write_text(json.dumps({"final_support": 0.5}), encoding="utf-8")
    (tmp_path / "half").mkdir()
    (tmp_path / "half" / "comparison.md").write_text("x", encoding="utf-8")
    (tmp_path / "photos").mkdir()
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")

    found = {e["name"]: e for e in list_runs(tmp_path)}
    assert set(found) == {"damaged", "stopped", "half"}
    assert "damaged" in found["damaged"]["about"]
    assert found["stopped"]["kind"] == "unfinished" and "baseline" in found["stopped"]["about"]
    assert "missing or damaged" in found["half"]["about"]
    assert not any(e["mock"] for e in found.values())


def test_missing_and_empty_folders(tmp_path, capsys):
    assert main(["runs", str(tmp_path / "nowhere")]) == 2
    assert "no runs folder" in capsys.readouterr().err
    assert main(["runs", str(tmp_path)]) == 0
    assert "no runs in" in capsys.readouterr().out


def test_a_run_folder_given_to_runs_points_at_its_parent(tmp_path, capsys):
    f = tmp_path / "s.yaml"
    f.write_text(YAML, encoding="utf-8")
    out = tmp_path / "runs"
    assert main(["run", str(f), "--mock", "--rounds", "2", "--out", str(out)]) == 0
    run = next(out.iterdir())
    capsys.readouterr()
    assert main(["runs", str(run)]) == 0
    captured = capsys.readouterr()
    assert "no runs in" in captured.out
    assert "is a run" in captured.err and str(out.resolve()) in captured.err
    assert main(["runs", str(out)]) == 0 and "hint" not in capsys.readouterr().err


def test_wrongly_typed_tables_are_reported_not_crashed_on(tmp_path):
    for name, table, data in (("c", "comparison", {"variants": 5, "missing": 3}),
                              ("s", "sweep", {"points": "x", "missing": True})):
        (tmp_path / name).mkdir()
        (tmp_path / name / f"{table}.md").write_text("x", encoding="utf-8")
        (tmp_path / name / f"{table}.json").write_text(json.dumps(data), encoding="utf-8")
    assert [e["about"] for e in list_runs(tmp_path)] == ["sweep.json is missing or damaged",
                                                         "comparison.json is missing or damaged"]


def test_an_incomplete_table_says_how_many_runs_are_missing(tmp_path):
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "comparison.md").write_text("x", encoding="utf-8")
    (tmp_path / "c" / "comparison.json").write_text(
        json.dumps({"variants": [{"label": "a", "support_mean": 0.4}], "missing": ["b", "c"]}), encoding="utf-8")
    assert list_runs(tmp_path)[0]["about"] == "1 variants, best a: support 40% · incomplete, 2 not run"


def test_json_lists_the_same_entries(tmp_path, capsys):
    f = tmp_path / "s.yaml"
    f.write_text(YAML, encoding="utf-8")
    out = tmp_path / "runs"
    assert main(["run", str(f), "--mock", "--out", str(out)]) == 0
    capsys.readouterr()
    assert main(["runs", str(out), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == list_runs(out)
    (tmp_path / "empty").mkdir()
    assert main(["runs", str(tmp_path / "empty"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_a_run_says_how_many_people_were_interviewed(tmp_path):
    run = tmp_path / "20261212-000000-x"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"baseline_support": 0.3, "final_support": 0.4}), encoding="utf-8")
    assert "interviewed" not in list_runs(tmp_path)[0]["about"]
    lines = [{"agent": 4, "question": "q", "answer": "a"}, {"agent": 4, "question": "q", "answer": "b"},
             {"agent": 9, "question": "q", "answer": "c"}]
    (run / "interviews.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines) + "{torn",
                                          encoding="utf-8")
    assert list_runs(tmp_path)[0]["about"].endswith("· 2 interviewed")


def test_a_comparison_totals_interviews_across_its_variants(tmp_path):
    comp = tmp_path / "20261212-000000-x-compare"
    comp.mkdir()
    (comp / "comparison.md").write_text("x", encoding="utf-8")
    (comp / "comparison.json").write_text(
        json.dumps({"variants": [{"label": "a", "support_mean": 0.4}, {"label": "b", "support_mean": 0.3}]}),
        encoding="utf-8")
    for name in ("a", "b", "c"):
        (comp / name).mkdir()
        (comp / name / "summary.json").write_text(json.dumps({"final_support": 0.4}), encoding="utf-8")
    assert "interviewed" not in list_runs(tmp_path)[0]["about"]
    one = {"agent": 1, "question": "q", "answer": "a"}
    (comp / "a" / "interviews.jsonl").write_text(
        json.dumps(one) + "\n" + json.dumps({**one, "agent": 2}) + "\n", encoding="utf-8")
    assert list_runs(tmp_path)[0]["about"].endswith("support 40% · 2 interviewed in 1 run")
    (comp / "c" / "interviews.jsonl").write_text(json.dumps(one) + "\n", encoding="utf-8")
    assert list_runs(tmp_path)[0]["about"].endswith(" · 3 interviewed in 2 runs")


def test_scenario_filter_keeps_only_that_scenarios_runs(tmp_path, capsys):
    out = tmp_path / "runs"
    for name in ("Ring road", "Bike lanes"):
        f = tmp_path / f"{name}.yaml"
        f.write_text(YAML.replace("name: x", f"name: {name}"), encoding="utf-8")
        assert main(["run", str(f), "--mock", "--out", str(out)]) == 0
        assert main(["compare", str(f), "--mock", "--out", str(out)]) == 0
    (out / "stray").mkdir()  # a folder with no saved scenario is matched on its folder name
    (out / "stray" / "summary.json").write_text(json.dumps({"final_support": 0.5}), encoding="utf-8")

    entries = list_runs(out)
    assert {e["scenario"] for e in entries} == {"Ring road", "Bike lanes", None}

    capsys.readouterr()
    assert main(["runs", str(out), "--scenario", "RING", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert len(shown) == 2 and {e["kind"] for e in shown} == {"run", "compare"}
    assert all(e["scenario"] == "Ring road" for e in shown)

    assert main(["runs", str(out), "--scenario", "stray"]) == 0
    assert "stray" in capsys.readouterr().out
    assert main(["runs", str(out), "--scenario", "ferry"]) == 0
    assert "no runs of a scenario matching 'ferry'" in capsys.readouterr().out
    assert main(["runs", str(out), "--scenario", " "]) == 2
