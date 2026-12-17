"""A settings path that cannot be read leaves geo-routing off and names the file."""

from __future__ import annotations

import errno
import logging
from pathlib import Path

import pytest

from zerkalo.cli import main
from zerkalo.settings import GeoSettingsError, load_settings


def _deny(monkeypatch, target: Path) -> None:
    """stat() on the target fails as under a folder without search permission (also as root)."""
    real = Path.stat

    def stat(self, *args, **kwargs):
        if self == target:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)


def test_locked_settings_path_stays_off_and_is_named(tmp_path, monkeypatch, caplog):
    path = tmp_path / "s.json"
    monkeypatch.setenv("ZERKALO_SETTINGS_PATH", str(path))
    _deny(monkeypatch, path)
    with caplog.at_level(logging.WARNING, logger="zerkalo.settings"):
        assert load_settings().geo_routing is False
    assert str(path) in caplog.text
    with pytest.raises(GeoSettingsError, match="Permission denied"):
        load_settings(strict=True)


def test_over_long_settings_name_stays_off(tmp_path, monkeypatch):
    monkeypatch.setenv("ZERKALO_SETTINGS_PATH", str(tmp_path / ("a" * 300)))
    assert load_settings().geo_routing is False


def test_invalid_file_warning_names_the_file(tmp_path, monkeypatch, caplog):
    path = tmp_path / "s.json"
    path.write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("ZERKALO_SETTINGS_PATH", str(path))
    with caplog.at_level(logging.WARNING, logger="zerkalo.settings"):
        assert load_settings().geo_routing is False
    assert str(path) in caplog.text


def test_settings_command_reports_a_locked_path(tmp_path, monkeypatch, capsys):
    path = tmp_path / "s.json"
    monkeypatch.setenv("ZERKALO_SETTINGS_PATH", str(path))
    _deny(monkeypatch, path)
    assert main(["settings"]) != 0
    err = capsys.readouterr().err
    assert "cannot read settings" in err and str(path) in err
