"""Parse and validate configured LLM providers (AI_PROVIDERS_JSON / AI_PROVIDERS_FILE).

Any LLM is added by configuration alone: a JSON array of entries such as
``{"name":"mistral","kind":"openai","baseUrl":"https://api.mistral.ai/v1",
"apiKeyEnv":"MISTRAL_API_KEY","smart":["mistral-large-latest"],"fast":["mistral-small-latest"],
"priority":20}``. The API key is only ever read from the env var named by ``apiKeyEnv``;
an entry that embeds a literal key is rejected, and keys are never logged.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any

KINDS = ("openai", "anthropic", "gemini")
GOOGLE_PRIORITY = 10
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_KEY_FIELDS = {"apikey", "api_key", "key", "token", "secret", "password", "authorization"}
_SECRET_HEADERS = {"authorization", "x-api-key", "api-key", "x-goog-api-key", "proxy-authorization"}
_KNOWN = {"name", "kind", "baseurl", "apikeyenv", "smart", "fast", "priority", "headers", "enabled"}
_HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")  # RFC 9110 token
_HEADER_VALUE = re.compile(r"[^\x00-\x08\x0a-\x1f\x7f]*")  # no CR/LF/NUL: they would split the request


@dataclass
class ProviderSpec:
    name: str
    kind: str
    base_url: str = ""
    api_key_env: str = ""
    smart: list[str] | str = field(default_factory=list)
    fast: list[str] | str = field(default_factory=list)
    priority: float = 50
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return os.environ.get(self.api_key_env, "").strip() if self.api_key_env else ""


def _latin1(value: str) -> bool:
    try:
        value.encode("latin-1")
    except UnicodeEncodeError:
        return False
    return True


def _models(v: Any, label: str) -> list[str] | str:
    if v is None:
        return []
    if v == "auto":
        return "auto"
    # Ids are stripped (a pasted trailing newline names a model that never exists); blank ones are refused.
    if isinstance(v, list) and all(isinstance(x, str) and x.strip() for x in v):
        return [x.strip() for x in v]
    raise ValueError(f'{label} must be "auto" or a list of model ids')


def parse_entry(raw: Any) -> ProviderSpec | None:
    """One validated spec, or None when the entry is disabled. Raises ValueError if bad."""
    if not isinstance(raw, dict):
        raise ValueError("entry must be an object")
    lowered = {str(k).lower(): k for k in raw}
    for k in lowered:
        if k in _KEY_FIELDS:
            raise ValueError(f"literal secret field '{lowered[k]}' is not allowed; use apiKeyEnv")
    if raw.get("enabled", True) is False:
        return None
    name, kind = str(raw.get("name", "")).strip(), raw.get("kind")
    if not name or not re.fullmatch(r"[\w.\-]+", name):
        raise ValueError("name is required (letters, digits, . _ -)")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    # Stripped and matched whole: a pasted "MY_KEY" plus newline passed `^…$` (which matches before
    # a final newline) and then named no variable, so the provider was silently dropped for want of a key.
    env = str(raw.get("apiKeyEnv") or "").strip()
    if env and not _ENV_NAME.fullmatch(env):
        raise ValueError("apiKeyEnv must be an environment variable NAME, not a key")
    headers = raw.get("headers") or {}
    if not isinstance(headers, dict) or not all(isinstance(v, str) for v in headers.values()):
        raise ValueError("headers must be an object of strings")
    if any(h.lower() in _SECRET_HEADERS for h in headers):
        raise ValueError("auth headers are not allowed in headers; use apiKeyEnv")
    # Checked here, not left to urllib, which would only fail mid-run on the first request.
    if not all(_HEADER_NAME.fullmatch(h) and _HEADER_VALUE.fullmatch(v) for h, v in headers.items()):
        raise ValueError("headers must be plain names with single-line values")
    # http.client sends header values as Latin-1: "X-Title: Зеркало" failed every request with a
    # UnicodeEncodeError that the per-model handler swallowed, so the provider silently never answered.
    if not all(_latin1(v) for v in headers.values()):
        raise ValueError("header values must be Latin-1 text (percent-encode other characters)")
    base = str(raw.get("baseUrl") or "").strip().rstrip("/")
    if kind != "gemini" and not base.lower().startswith(("http://", "https://")):
        raise ValueError("baseUrl (http/https) is required")
    raw_prio = raw.get("priority", 50)
    try:
        if isinstance(raw_prio, bool):
            raise TypeError
        prio = float(raw_prio)
    except (TypeError, ValueError):
        raise ValueError("priority must be a number") from None
    if not math.isfinite(prio):
        raise ValueError("priority must be a finite number")
    return ProviderSpec(name, kind, base, env, _models(raw.get("smart"), "smart"),
                        _models(raw.get("fast"), "fast"), prio, dict(headers))


def parse_specs(text: str, warn: Any = None) -> list[ProviderSpec]:
    """Parse a JSON array. A bad entry is skipped with one warning, never a crash."""
    warn = warn or (lambda m: print(f"zerkalo: {m}", file=sys.stderr))
    try:
        data = json.loads(text.lstrip("﻿"))  # BOM from a file pasted into AI_PROVIDERS_JSON
    except (ValueError, RecursionError):  # RecursionError: JSON nested thousands deep
        warn("AI providers config is not valid JSON; ignored")
        return []
    if not isinstance(data, list):
        warn("AI providers config must be a JSON array; ignored")
        return []
    out: list[ProviderSpec] = []
    for i, raw in enumerate(data):
        try:
            spec = parse_entry(raw)
        except ValueError as e:
            warn(f"AI provider entry {i} skipped: {e}")
            continue
        if spec and spec.kind != "gemini" and not spec.smart and not spec.fast:
            # No model to ask: the provider was kept in the chain yet never answered, with no word why.
            warn(f'AI provider entry {i} ({spec.name}) skipped: give smart or fast (a list of model ids, or "auto")')
            continue
        if spec:
            out.append(spec)
    return out


def load_specs(environ: Any = None, warn: Any = None) -> list[ProviderSpec]:
    env = os.environ if environ is None else environ
    warn = warn or (lambda m: print(f"zerkalo: {m}", file=sys.stderr))
    specs: list[ProviderSpec] = []
    if env.get("AI_PROVIDERS_JSON"):
        specs += parse_specs(env["AI_PROVIDERS_JSON"], warn)
    path = (env.get("AI_PROVIDERS_FILE") or "").strip()
    if path:
        try:
            # utf-8-sig: Windows Notepad saves a BOM, which json.loads rejects; "~" from a quoted .env value
            with open(os.path.expanduser(path), encoding="utf-8-sig") as f:
                specs += parse_specs(f.read(), warn)
        except (OSError, UnicodeDecodeError):
            warn("AI_PROVIDERS_FILE unreadable; ignored")
    # The same name twice (pasted into both AI_PROVIDERS_JSON and the file, or copied within one) put the
    # provider in the chain twice: every failed call was retried on it, doubling cost and wait.
    seen: set[str] = set()
    out: list[ProviderSpec] = []
    for s in specs:
        if s.name.lower() in seen:
            warn(f"AI provider {s.name!r} is defined more than once; the first definition is used")
            continue
        seen.add(s.name.lower())
        out.append(s)
    return out
