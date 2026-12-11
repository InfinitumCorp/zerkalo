"""zerkalo export on a compare or sweep folder: comparison.csv / sweep.csv."""

import asyncio
import csv
import json

import pytest

from zerkalo.cli import main
from zerkalo.compare import compare
from zerkalo.config import load_scenario
from zerkalo.export import export_summary, summary_kind
from zerkalo.llm import MockLLM
from zerkalo.sweep import sweep

EXAMPLE = "examples/weekend-pedestrian/scenario.yaml"


def _scenario():
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds = 30, 4, 3
    return sc


def _read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def compared(tmp_path_factory):
    out = tmp_path_factory.mktemp("cmp")
    asyncio.run(compare(_scenario(), MockLLM(), out))
    return out


@pytest.fixture(scope="module")
def swept(tmp_path_factory):
    out = tmp_path_factory.mktemp("sweep")
    asyncio.run(sweep(_scenario(), MockLLM(), out, "reach", [0.1, 0.4]))
    return out


def test_comparison_csv_has_a_row_per_variant_best_first(compared):
    rows = _read(export_summary(compared))
    data = json.loads((compared / "comparison.json").read_text(encoding="utf-8"))
    assert [r["label"] for r in rows] == [v["label"] for v in data["variants"]]
    assert [r["rank"] for r in rows] == [str(i) for i in range(1, len(rows) + 1)]
    assert {r["status"] for r in rows} == {"finished"}
    first = data["variants"][0]
    assert float(rows[0]["support_mean"]) == pytest.approx(first["support_mean"])
    for name, shift in first["segment_shifts"].items():
        assert float(rows[0][f"shift: {name}"]) == pytest.approx(shift)
    with_spread = next(v for v in data["variants"] if v.get("spread"))
    row = next(r for r in rows if r["label"] == with_spread["label"])
    assert int(row["sharers"]) == with_spread["spread"]["sharers"]
    assert "segment_shifts" not in rows[0] and "spread" not in rows[0]


def test_sweep_csv_names_the_varied_setting_and_marks_the_best(swept):
    rows = _read(export_summary(swept))
    data = json.loads((swept / "sweep.json").read_text(encoding="utf-8"))
    assert [float(r["reach"]) for r in rows] == [0.1, 0.4]
    assert [r["best"] for r in rows].count("yes") == 1
    best = next(r for r in rows if r["best"] == "yes")
    assert float(best["reach"]) == data["best_value"]
    assert "value" not in rows[0]


def test_unfinished_variants_are_rows_marked_not_finished(tmp_path):
    data = {"param": "reach", "best_value": 0.1, "missing": [0.4],
            "points": [{"value": 0.1, "run": "reach-0.1", "support_mean": 0.3}]}
    (tmp_path / "sweep.json").write_text(json.dumps(data), encoding="utf-8")
    rows = _read(export_summary(tmp_path))
    assert [(r["reach"], r["status"], r["support_mean"]) for r in rows] == [
        ("0.1", "finished", "0.3"), ("0.4", "not finished", "")]


@pytest.mark.parametrize("name,content,message", [
    ("comparison.json", "{oops", "not valid JSON"),
    ("comparison.json", '{"variants": {}}', "variants must be a list"),
    ("sweep.json", '{"points": []}', "param must be"),
    ("sweep.json", '{"param": "reach", "points": [], "missing": 3}', "missing must be a list"),
])
def test_cli_export_names_a_damaged_table_and_writes_nothing(tmp_path, capsys, name, content, message):
    (tmp_path / name).write_text(content, encoding="utf-8")
    assert main(["export", str(tmp_path)]) == 2
    assert message in capsys.readouterr().err
    assert not list(tmp_path.glob("*.csv"))


def test_cli_export_a_compare_folder_from_the_command_line(tmp_path, capsys):
    assert main(["compare", EXAMPLE, "--mock", "--rounds", "3", "--out", str(tmp_path)]) == 0
    folder = next(p for p in tmp_path.iterdir() if (p / "comparison.json").is_file())
    capsys.readouterr()
    assert main(["export", str(folder), "--out", str(tmp_path / "csv")]) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "csv" / "comparison.csv")
    assert _read(tmp_path / "csv" / "comparison.csv")
    # A variant run inside it still exports as a run.
    variant = next(p for p in folder.iterdir() if (p / "summary.json").is_file())
    assert main(["export", str(variant)]) == 0
    assert (variant / "posts.csv").is_file()


def test_summary_kind(tmp_path):
    assert summary_kind(tmp_path) is None
    (tmp_path / "sweep.json").write_text("{}", encoding="utf-8")
    assert summary_kind(tmp_path) == "sweep"
