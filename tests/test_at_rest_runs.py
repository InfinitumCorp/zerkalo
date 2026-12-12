"""With INF512_MASTER_KEY set, everything a run, compare or sweep writes is sealed and still usable."""

from __future__ import annotations

from pathlib import Path

import pytest

from zerkalo import cli, inf5, rundata
from zerkalo.llm import MockLLM

SCENARIO = Path(__file__).resolve().parents[1] / "examples" / "weekend-pedestrian" / "scenario.yaml"
KEY = "ab" * 64


def zerkalo(*argv) -> int:
    try:
        cli.main([str(x) for x in argv])
    except SystemExit as e:
        return int(e.code or 0)
    return 0


def only_folder(path: Path) -> Path:
    (folder,) = [p for p in path.iterdir() if p.is_dir()]
    return folder


def plaintext_files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and not inf5.has_inf5_header(p.read_bytes()))


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("INF512_MASTER_KEY", KEY)


def test_compare_leaves_no_plaintext_and_can_be_resumed(tmp_path, key, capsys):
    args = ("compare", SCENARIO, "--mock", "--rounds", 3, "--seeds", 2)
    assert zerkalo(*args, "--out", tmp_path) == 0
    folder = only_folder(tmp_path)
    assert (folder / "comparison.json").is_file() and (folder / "baseline" / "replicates.json").is_file()
    assert plaintext_files(folder) == []
    assert zerkalo(*args, "--resume", folder) == 0
    assert plaintext_files(folder) == []
    capsys.readouterr()
    assert zerkalo("runs", tmp_path) == 0
    out = capsys.readouterr().out
    assert "variants, best" in out and "damaged" not in out


def test_sweep_leaves_no_plaintext_and_prints_its_table(tmp_path, key, capsys):
    assert zerkalo("sweep", SCENARIO, "--mock", "--rounds", 3, "--param", "reach",
                   "--values", "0.1,0.3", "--out", tmp_path) == 0
    folder = only_folder(tmp_path)
    assert plaintext_files(folder) == []
    assert "|" in capsys.readouterr().out
    assert zerkalo("runs", tmp_path) == 0
    out = capsys.readouterr().out
    assert "over 2 value(s)" in out and "[mock]" in out


def test_report_still_knows_what_a_sealed_run_was(tmp_path, key, capsys, monkeypatch):
    assert zerkalo("run", SCENARIO, "--mock", "--rounds", 3, "--out", tmp_path) == 0
    folder = only_folder(tmp_path)
    assert cli._is_mock_run(folder) is True
    assert cli._saved_scenario_name(folder)
    saved = rundata.read_json(folder / "scenario.json", dict)
    assert cli._saved_models(folder).agent == saved["models"]["agent"]
    monkeypatch.setattr(cli, "make_llm", lambda *a, **k: MockLLM())  # the warning is for real reports
    capsys.readouterr()
    assert zerkalo("report", folder) == 0
    assert "made with --mock" in capsys.readouterr().err
    assert plaintext_files(folder) == []


def test_interrupted_sealed_write_keeps_the_previous_file(tmp_path, key, monkeypatch):
    path = tmp_path / "summary.json"
    rundata.write_artifact(path, "first")

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(rundata.os, "replace", fail)
    with pytest.raises(OSError):
        rundata.write_artifact(path, "second")
    assert rundata.read_text(path) == "first"
    assert [p.name for p in tmp_path.iterdir()] == ["summary.json"]


def test_interrupted_migration_keeps_the_plaintext(tmp_path, key, monkeypatch):
    path = tmp_path / "summary.json"
    path.write_text("legacy", encoding="utf-8")

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(rundata.os, "replace", fail)
    assert inf5.AtRest(inf5.load_master()).read_bytes(path) == b"legacy"
    assert path.read_bytes() == b"legacy"


def test_sealed_rewrite_keeps_the_file_mode_and_follows_links(tmp_path, key):
    real = tmp_path / "real"
    real.write_text("legacy", encoding="utf-8")
    real.chmod(0o600)
    link = tmp_path / "summary.json"
    link.symlink_to(real)
    inf5.AtRest(inf5.load_master()).read_bytes(link)
    assert link.is_symlink() and inf5.has_inf5_header(real.read_bytes())
    assert real.stat().st_mode & 0o777 == 0o600
