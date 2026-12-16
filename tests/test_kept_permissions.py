"""Rewriting a plaintext file must not widen the permissions someone gave it."""

from __future__ import annotations

import os
import stat

import pytest

from zerkalo.rundata import read_text, write_artifact, write_text_atomic

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


@pytest.mark.parametrize("write", [write_text_atomic, write_artifact])
def test_rewriting_a_private_file_keeps_it_private(tmp_path, monkeypatch, write):
    monkeypatch.delenv("INF512_MASTER_KEY", raising=False)
    path = tmp_path / "report.md"
    path.write_text("old", encoding="utf-8")
    path.chmod(0o600)
    write(path, "new")
    assert path.read_text(encoding="utf-8") == "new"
    assert _mode(path) == 0o600


def test_a_new_file_gets_the_usual_permissions(tmp_path):
    plain = tmp_path / "plain.txt"
    plain.write_text("x", encoding="utf-8")
    write_text_atomic(tmp_path / "new.txt", "x")
    assert _mode(tmp_path / "new.txt") == _mode(plain)


def test_a_link_is_replaced_not_written_through(tmp_path):
    target = tmp_path / "elsewhere.txt"
    target.write_text("untouched", encoding="utf-8")
    target.chmod(0o600)
    link = tmp_path / "report.md"
    link.symlink_to(target)
    write_text_atomic(link, "new")
    assert target.read_text(encoding="utf-8") == "untouched"
    assert not link.is_symlink()
    assert _mode(link) == 0o600


def test_a_sealed_artifact_replaces_a_link_and_does_not_write_through_it(tmp_path, monkeypatch):
    """A run folder from someone else may hold report.md as a link to one of your own files."""
    monkeypatch.setenv("INF512_MASTER_KEY", "ab" * 64)
    target = tmp_path / "elsewhere.txt"
    target.write_text("untouched", encoding="utf-8")
    target.chmod(0o600)
    link = tmp_path / "report.md"
    link.symlink_to(target)
    write_artifact(link, "new")
    assert target.read_text(encoding="utf-8") == "untouched"
    assert not link.is_symlink()
    assert read_text(link) == "new"
    assert _mode(link) == 0o600
