"""Keep the suite on the default (geo-routing off) unless a test opts in."""

from __future__ import annotations

import pytest

from zerkalo.settings import set_cli_geo_override

# Env vars that change which LLM backend `make_llm` builds. Cleared so the
# suite does not depend on the machine running it (a global GEMINI_API_KEY,
# AI_PROVIDERS_JSON, ... would otherwise redirect mocked-backend assertions).
LLM_ENV_VARS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ZERKALO_LLM",
    "ZERKALO_OPEN_WEIGHTS_URL",
    "ZERKALO_OPEN_WEIGHTS_KEY",
    "AI_PROVIDERS_JSON",
    "AI_PROVIDERS_FILE",
)

# A global INF512_MASTER_KEY would silently encrypt every artifact this suite
# writes; tests that exercise encryption set it themselves and clean up after.
monkeypatch_target = "INF512_MASTER_KEY"


@pytest.fixture(autouse=True)
def hermetic_llm_env(monkeypatch):
    for name in LLM_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    # Suite defaults to no master key (plaintext artifacts); tests opt in locally.
    monkeypatch.delenv(monkeypatch_target, raising=False)


@pytest.fixture(autouse=True)
def geo_routing_off(monkeypatch, tmp_path):
    monkeypatch.setenv("ZERKALO_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.delenv("INFINITUM_GEO_ENABLED", raising=False)
    monkeypatch.delenv("ZERKALO_GEO_DIR", raising=False)
    set_cli_geo_override(None)
    yield
    set_cli_geo_override(None)
