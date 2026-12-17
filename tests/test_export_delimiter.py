"""`zerkalo export --delimiter` for spreadsheets whose list separator is not a comma."""

import csv
import io
import json

import pytest

from zerkalo.cli import main
from zerkalo.export import DELIMITERS, to_csv

FORMULA_STARTS = ("=", "+", "-", "@", "＝", "＋", "－", "＠")


def _rows(text, delimiter):
    return list(csv.reader(io.StringIO(text.lstrip("﻿"), newline=""), delimiter=delimiter))


def test_semicolon_writes_decimal_commas_for_numbers_only():
    text = to_csv(("n", "f", "t"), [{"n": 3, "f": -0.5, "t": "v1.5"}], ";")
    assert _rows(text, ";") == [["n", "f", "t"], ["3", "-0,5", "v1.5"]]


@pytest.mark.parametrize("delimiter", [",", "\t"])
def test_other_delimiters_keep_the_decimal_point(delimiter):
    text = to_csv(("f",), [{"f": -0.5}], delimiter)
    assert _rows(text, delimiter) == [["f"], ["-0.5"]]


@pytest.mark.parametrize("delimiter", [";", "\t"])
@pytest.mark.parametrize("separator", [",", ";", "\t", "\n"])
@pytest.mark.parametrize("start", FORMULA_STARTS)
def test_no_formula_cell_whatever_separator_the_reader_uses(delimiter, separator, start):
    text = to_csv(("id", "text"), [{"id": 1, "text": f"ok{separator}{start}SUM(1)"}], delimiter)
    for reader in DELIMITERS.values():
        cells = [c for row in _rows(text, reader) for c in row]
        assert not [c for c in cells if c.startswith(FORMULA_STARTS)]


def _make_run(folder):
    folder.mkdir()
    agent = {"id": "a1", "name": "Ann", "segment": "s", "age": 30, "occupation": "o", "city": "c",
             "is_llm": False, "influence": 0.25, "certainty": 0.5, "susceptibility": 0.5,
             "activity": 0.5, "initial_stance": 0.0, "stance": -0.5}
    (folder / "agents.json").write_text(json.dumps([agent]), encoding="utf-8")
    row = {"round": 0, "support": 0.0, "oppose": 1.0, "neutral": 0.0, "mean": -0.5, "polarization": 0.0,
           "exposed": 1, "posts": 0, "reposts": 0}
    (folder / "timeline.json").write_text(json.dumps([row]), encoding="utf-8")
    (folder / "posts.jsonl").write_text("", encoding="utf-8")


@pytest.mark.parametrize("name", sorted(DELIMITERS))
def test_command_uses_the_chosen_delimiter(tmp_path, monkeypatch, capsys, name):
    monkeypatch.delenv("INF512_MASTER_KEY", raising=False)
    run = tmp_path / "run"
    _make_run(run)
    assert main(["export", str(run), "--delimiter", name]) == 0
    header, row = _rows((run / "agents.csv").read_text(encoding="utf-8"), DELIMITERS[name])
    assert row[header.index("change")] == ("-0,5" if name == "semicolon" else "-0.5")


def test_unknown_delimiter_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["export", str(tmp_path), "--delimiter", "|"])
    assert stop.value.code == 2
