"""`zerkalo … | head` closes the pipe early; the command still has to finish its work."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from zerkalo.cli import main

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Windows reports a closed pipe differently")


def closed_pipe(*args: str, stderr_too: bool = False) -> subprocess.CompletedProcess:
    read, write = os.pipe()
    os.close(read)  # the reader is gone before the first line
    try:
        return subprocess.run([sys.executable, "-m", "zerkalo", *args], cwd=ROOT, stdout=write,
                              stderr=write if stderr_too else subprocess.PIPE, text=True, timeout=120)
    finally:
        os.close(write)


@pytest.fixture
def scenario(tmp_path):
    assert main(["init", str(tmp_path / "s")]) == 0
    return str(tmp_path / "s" / "scenario.yaml")


@pytest.mark.parametrize("stderr_too", [False, True])
def test_compare_still_writes_every_report(scenario, tmp_path, stderr_too):
    done = closed_pipe("compare", scenario, "--mock", "--report", "--rounds", "2", "--out", str(tmp_path / "o"),
                       stderr_too=stderr_too)
    assert done.returncode == 0, done.stderr
    assert not done.stderr or "Broken pipe" not in done.stderr
    (out,) = (tmp_path / "o").iterdir()
    variants = [p for p in out.iterdir() if p.is_dir()]
    assert len(variants) >= 2
    assert all((p / "report.html").is_file() for p in variants)


def test_output_left_in_the_buffer_is_not_an_error(tmp_path):
    done = closed_pipe("runs", str(tmp_path))  # one unflushed line, written only at exit
    assert done.returncode == 0
    assert done.stderr == ""
