"""`zerkalo init` creates files and never writes over, or through, what is already there."""

import pytest

from zerkalo.cli import main


def _link(link, target):
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")


def test_dangling_scenario_link_is_not_written_through(tmp_path, capsys):
    project, outside = tmp_path / "project", tmp_path / "outside.txt"
    project.mkdir()
    _link(project / "scenario.yaml", outside)

    assert main(["init", str(project)]) == 1

    assert not outside.exists()
    assert "already exists" in capsys.readouterr().err


def test_dangling_brief_link_is_not_written_through(tmp_path):
    project, outside = tmp_path / "project", tmp_path / "outside.txt"
    (project / "seed").mkdir(parents=True)
    _link(project / "seed" / "brief.md", outside)

    assert main(["init", str(project)]) == 0

    assert not outside.exists()
    assert (project / "scenario.yaml").is_file()


def test_existing_files_survive(tmp_path):
    (tmp_path / "seed").mkdir()
    brief = tmp_path / "seed" / "brief.md"
    brief.write_text("my notes\n", encoding="utf-8")

    assert main(["init", str(tmp_path)]) == 0
    scenario = tmp_path / "scenario.yaml"
    scenario.write_text("edited\n", encoding="utf-8")
    assert main(["init", str(tmp_path)]) == 1

    assert brief.read_text(encoding="utf-8") == "my notes\n"
    assert scenario.read_text(encoding="utf-8") == "edited\n"
