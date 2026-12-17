"""Saved options. Cyber geo-routing is off unless a person turns it on."""

from __future__ import annotations

import json
import logging
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from .rundata import ensure_dir, write_bytes_atomic

log = logging.getLogger("zerkalo.settings")

_ON = {"1", "true", "yes", "on"}
_OFF = {"0", "false", "no", "off"}
_cli_override: bool | None = None


class GeoSettingsError(ValueError):
    """INFINITUM_GEO_ENABLED is set to a value this program does not understand."""


@dataclass
class Settings:
    geo_routing: bool = False


def settings_path() -> Path:
    # Stripped: a pasted trailing newline would otherwise name a different, empty settings file.
    override = (os.environ.get("ZERKALO_SETTINGS_PATH") or "").strip()
    if override:
        return Path(override).expanduser()  # "~/x.json" from a quoted value is not a folder named "~"
    xdg = (os.environ.get("XDG_CONFIG_HOME") or "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "zerkalo" / "settings.json"


def set_cli_geo_override(value: bool | None) -> None:
    """One-run override from `--geo-routing` / `--no-geo-routing`. None clears it."""
    global _cli_override
    _cli_override = value


def load_settings(*, strict: bool = False) -> Settings:
    path = settings_path()
    try:
        try:
            # stat, not is_file(): a locked folder or an over-long name is an error, not "no file".
            mode = path.stat().st_mode
        except (FileNotFoundError, NotADirectoryError):
            return Settings()
        if stat.S_ISDIR(mode):  # `zerkalo settings` used to report "off" and point at a folder
            raise ValueError("it is a folder, not a file")
        if not stat.S_ISREG(mode):  # a pipe or device: reading one could block forever
            return Settings()
        raw = path.read_text(encoding="utf-8-sig")  # hand-edited on Windows: PowerShell 5 writes a BOM
        if not raw.strip():  # an empty file (created by hand, or truncated) holds no settings
            return Settings()
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("settings file must be a JSON object")
        if "geo_routing" not in data:
            return Settings()
        value = data["geo_routing"]
        if not isinstance(value, bool):
            raise ValueError("geo_routing must be true or false")
        return Settings(geo_routing=value)
    except (OSError, ValueError, RecursionError) as exc:  # RecursionError: JSON nested thousands deep
        if strict:
            raise GeoSettingsError(f"cannot read settings {path}: {exc}") from exc
        log.warning("cyber geo-routing settings %s unreadable (%s); staying off", path, exc)
        return Settings()


def _existing_object(path: Path) -> dict:
    """The settings file's JSON object, or {} when it is missing or unreadable (a save repairs it)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(settings: Settings) -> Path:
    path = settings_path()
    ensure_dir(path.parent)
    # Keys this version does not know (written by a newer release, or added by hand) survive a
    # save; only geo_routing is replaced.
    data = _existing_object(path)
    data["geo_routing"] = settings.geo_routing
    # Swapped in whole via a unique temp file: an interrupted save never leaves a half-written
    # file, and two `zerkalo settings` processes cannot write into each other's temp file.
    # Bytes variant: a symlinked settings file (dotfile managers) is followed rather than
    # replaced by a plain file, and a file someone made private (chmod 600) stays private.
    write_bytes_atomic(path, (json.dumps(data, indent=2) + "\n").encode("utf-8"))
    return path


def env_geo_override() -> bool | None:
    raw = os.environ.get("INFINITUM_GEO_ENABLED")
    if raw is None or raw.strip() == "":
        return None
    value = raw.strip().lower()
    if value in _ON:
        return True
    if value in _OFF:
        return False
    raise GeoSettingsError(
        "INFINITUM_GEO_ENABLED must be on or off (1, true, yes, on / 0, false, no, off)"
    )


def geo_routing_enabled(scenario=None) -> bool:
    """Resolve the cyber geo-routing switch. Default is off.

    Precedence: CLI flag, then INFINITUM_GEO_ENABLED, then an explicit
    `geo_routing` value on the scenario, then the saved settings file.
    """
    if _cli_override is not None:
        return _cli_override
    env = env_geo_override()
    if env is not None:
        return env
    if scenario is not None and "geo_routing" in getattr(scenario, "model_fields_set", ()):
        return bool(scenario.geo_routing)
    return load_settings().geo_routing
