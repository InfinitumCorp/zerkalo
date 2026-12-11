"""Pluggable LLM providers: any OpenAI-compatible or Anthropic Messages host by config.

``ConfiguredLLM`` has the same failover rules as the Google backend: ranked models, a
cool-down per failing model (24 h when a 429 says the plan has no quota, ``Retry-After``
or ~60 s otherwise), then the next provider in the chain (``fallback``) answers.
The neutral format is the repo's own: ``system`` + ``[{role, content}]`` in, text or a
validated pydantic object out. Keys come only from the env var named by ``apiKeyEnv``.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

from .google_ai import (_EXCLUDE, BAD_KEY_COOLDOWN, LIST_TIMEOUT, REQUEST_TIMEOUT, GoogleAPIError, budget_left,
                        request_timeout, strip_thoughts)
from .llm import MAX_ERROR_BODY_BYTES, Role, Usage, read_capped, urlopen

CACHE_SECONDS = 6 * 3600
DEFAULT_COOLDOWN = 60.0
_SMALL = re.compile(r"mini|small|lite|flash|haiku|instant|nano|8b|7b", re.I)
ANTHROPIC_VERSION = "2023-06-01"


def _request(method: str, url: str, headers: dict, body: dict | None = None, timeout: float = REQUEST_TIMEOUT) -> dict:
    import urllib.error
    import urllib.request

    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"content-type": "application/json", **headers})
    try:
        with urlopen(req, timeout=timeout) as res:
            return json.loads(read_capped(res))
    except urllib.error.HTTPError as e:
        ra = e.headers.get("Retry-After") if e.headers else None
        try:
            retry = float(ra) if ra else None
        except ValueError:
            retry = None
        try:
            body = e.read(MAX_ERROR_BODY_BYTES).decode("utf-8", "replace")
        finally:
            e.close()  # release the socket; a run with many failing calls otherwise leaks one per error
        raise GoogleAPIError(e.code, body, retry) from None


def _cooldown(e: GoogleAPIError) -> float:
    if e.status in (401, 403):
        return BAD_KEY_COOLDOWN
    return e.cooldown


def discover(spec: Any, get: Any) -> list[str]:
    """Ids from the provider's GET /models list (both OpenAI and Anthropic shape ``data[].id``)."""
    # Anthropic pages the list at 20 by default (oldest models could fill it); 1000 is its maximum.
    query = "?limit=1000" if spec.kind == "anthropic" else ""
    data = get(f"{spec.base_url}/models{query}", _auth(spec))
    ids = [str(m.get("id", "")) for m in data.get("data", []) if isinstance(m, dict)]
    return [i for i in ids if i and not _EXCLUDE.search(i)]


def _auth(spec: Any) -> dict:
    h = dict(spec.headers)
    if spec.kind == "anthropic":
        h["anthropic-version"] = ANTHROPIC_VERSION
        if spec.key:
            h["x-api-key"] = spec.key
    elif spec.key:
        h["authorization"] = f"Bearer {spec.key}"
    return h


def to_anthropic(system: str, messages: list[dict]) -> dict:
    """Neutral messages -> Anthropic Messages body parts (system is top level)."""
    return {"system": system, "messages": [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]}


def anthropic_text(out: dict) -> str:
    # A null or odd content list is no answer, not a crash: the crash skipped counting the billed call.
    blocks = out.get("content")
    return "".join(b["text"] for b in (blocks if isinstance(blocks, list) else [])
                   if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))


def anthropic_usage(out: dict) -> dict:
    u = out.get("usage")
    u = u if isinstance(u, dict) else {}  # null usage must not discard a good answer
    return {"usage": {"prompt_tokens": u.get("input_tokens", 0), "completion_tokens": u.get("output_tokens", 0)}}


def json_from_text(text: str) -> Any:
    """Parse JSON that may be wrapped in a code fence or prose (models without a JSON mode)."""
    t = strip_thoughts(text)
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", t)
    if m:
        t = m.group(1)
    try:
        return json.loads(t)
    except (ValueError, RecursionError):  # RecursionError: a reply nested thousands deep
        pass
    # The text is prose with an object in it. Find the first '{' whose balanced span
    # actually parses — a naive first-{…last-} slice breaks when the prose itself
    # contains braces ('{"c": 3} trailing words }') or precedes the real answer.
    dec = json.JSONDecoder()
    for i, ch in enumerate(t):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(t, i)  # an index, not t[i:]: no copy of the rest per '{'
            return obj
        except ValueError:
            continue
        except RecursionError:  # nested thousands deep: every later '{' is inside it, so retrying is
            break                # only quadratic work that ends the same way
    raise ValueError("no JSON object found")


class ConfiguredLLM:
    """One configured provider; ``fallback`` is the next provider in the chain."""

    def __init__(self, spec: Any, models: Any, fallback: Any, post: Any = None, get: Any = None, clock: Any = time.monotonic):
        self.spec, self.models, self.fallback = spec, models, fallback
        self._post = post or (lambda url, h, b, timeout=REQUEST_TIMEOUT: _request("POST", url, h, b, timeout))
        self._timed = post is None  # the built-in poster takes the call's remaining budget as its timeout
        # The `auto` listing runs on the event loop: with the 300 s request timeout a stalled /models
        # endpoint froze every concurrent agent call for minutes, again each minute while it failed.
        self._get = get or (lambda url, h: _request("GET", url, h, timeout=LIST_TIMEOUT))
        self._clock = clock
        self._cool: dict[str, float] = {}
        self._found: tuple[float, list[str]] | None = None
        self.sem = asyncio.Semaphore(models.concurrency)
        self.usage = Usage()

    def candidates(self, role: Role) -> list[str]:
        # A provider that lists only one tier serves both roles with it, instead of never answering the other.
        want = (self.spec.fast or self.spec.smart) if role == "agent" else (self.spec.smart or self.spec.fast)
        if want == "auto":
            want = self._auto(role)
        now = self._clock()
        return [m for m in want if self._cool.get(m, 0) <= now]

    def _auto(self, role: Role) -> list[str]:
        now = self._clock()
        if not self._found or now - self._found[0] > CACHE_SECONDS:
            try:
                self._found = (now, discover(self.spec, self._get))
            except Exception:  # noqa: BLE001 - listing failure is non-fatal
                self._found = (now - CACHE_SECONDS + DEFAULT_COOLDOWN, [])
        ids = self._found[1]
        small = [i for i in ids if _SMALL.search(i)]
        return small + [i for i in ids if i not in small] if role == "agent" else [i for i in ids if i not in small] + small

    def _call(self, model: str, system: str, messages: list[dict], schema: dict | None,
              timeout: float = REQUEST_TIMEOUT) -> tuple[str | None, dict]:
        """Post one completion. Returns ``(text, raw)`` where ``text`` is None when the 200
        body carries no usable content (empty choices list, missing message, blank text) so
        the caller fails over to the next model / fallback like ``GoogleLLM`` does."""
        s = self.spec
        if s.kind == "anthropic":
            sys_ = system + (f"\n\nReply with ONLY a JSON object matching this JSON Schema:\n{json.dumps(schema)}" if schema else "")
            out = self._send(f"{s.base_url}/messages", _auth(s), {"model": model, "max_tokens": 16000, **to_anthropic(sys_, messages)}, timeout)
            text = anthropic_text(out)
            return (text if text else None), anthropic_usage(out)
        body: dict[str, Any] = {"model": model, "messages": [{"role": "system", "content": system}, *messages]}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "output", "schema": schema}}
        out = self._send(f"{s.base_url}/chat/completions", _auth(s), body, timeout)
        choices = out.get("choices", [])
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return None, out
        msg = choices[0].get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):  # content-parts form: [{"type": "text", "text": "..."}]
            content = "".join(p.get("text") or "" for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
        return (content if isinstance(content, str) and content else None), out

    def _send(self, url: str, headers: dict, body: dict, timeout: float) -> dict:
        return self._post(url, headers, body, timeout=timeout) if self._timed else self._post(url, headers, body)

    async def _chat(self, role: Role, system: str, messages: list[dict], schema: dict | None,
                    parse: Any = None) -> Any:
        """First usable answer from this provider's candidate models, or None. ``parse``
        turns the text into the result; when it raises (JSON that misses the schema) the
        model is cooled like a failed call and the next candidate gets the request."""
        from .llm import _usage

        spent = 0.0
        for tries, model in enumerate(self.candidates(role)):
            if not budget_left(tries, spent):
                break  # bounded like GoogleLLM: the next provider answers
            try:
                async with self.sem:  # time queued here is not request time: only the request counts
                    t0 = self._clock()
                    try:
                        text, raw = await asyncio.to_thread(self._call, model, system, messages, schema, request_timeout(spent))
                    finally:
                        spent += max(0.0, self._clock() - t0)
                self.usage.add(_usage(raw))  # a 200 is billed even when unusable (null message, only thoughts, bad JSON)
                if text is not None:
                    cleaned = strip_thoughts(text)
                    if cleaned:
                        return parse(cleaned) if parse else cleaned
                self._cool[model] = self._clock() + DEFAULT_COOLDOWN
            except GoogleAPIError as e:
                self._cool[model] = self._clock() + _cooldown(e)
            except Exception:  # noqa: BLE001 - timeout / transport / odd body: next model
                self._cool[model] = self._clock() + DEFAULT_COOLDOWN
        return None

    async def structured(self, system, prompt, schema, *, role, hint=None):
        out = await self._chat(role, system, [{"role": "user", "content": prompt}], schema.model_json_schema(),
                               parse=lambda text: schema.model_validate(json_from_text(text)))
        if out is not None:
            return out
        return await self.fallback.structured(system, prompt, schema, role=role, hint=hint)

    async def text(self, system, messages, *, role, hint=None):
        text = await self._chat(role, system, messages, None)
        return text if text is not None else await self.fallback.text(system, messages, role=role, hint=hint)


def build_chain(base: Any, models: Any, specs: list[Any], google: Any | None = None, warn: Any = None) -> Any:
    """Order providers by priority (Google = 10, ties go to Google) with ``base`` last."""
    import sys

    from .google_ai import GoogleLLM, GoogleRouter, api_key
    from .provider_config import GOOGLE_PRIORITY, _latin1

    warn = warn or (lambda m: print(f"zerkalo: {m}", file=sys.stderr))
    items: list[tuple[float, int, Any]] = [(GOOGLE_PRIORITY, 0, "google")] if google else []
    for i, s in enumerate(specs):
        if s.api_key_env and not s.key:
            continue
        if not _latin1(s.key):
            # An HTTP header cannot carry it (a smart quote or Cyrillic letter pasted into the key):
            # every request failed inside the per-model handler and the provider silently never answered.
            warn(f"provider {s.name!r}: the key in ${s.api_key_env} has characters an HTTP header cannot carry; skipped")
            continue
        if s.kind == "gemini":
            # Without its own apiKeyEnv the entry reads GEMINI_API_KEY / GOOGLE_API_KEY. With neither set it
            # sent keyless requests to Google on every call before failing over; with one set it was a second
            # copy of the built-in Google backend, so every failed call was retried on Google twice.
            gkey = s.key or api_key()
            if not gkey or not _latin1(gkey):  # a key no header can carry: make_llm already warned
                warn(f"provider {s.name!r}: a gemini entry needs a key (apiKeyEnv, or GEMINI_API_KEY / "
                     "GOOGLE_API_KEY); skipped")
                continue
            if google and gkey == api_key():
                warn(f"provider {s.name!r}: uses the same Google key as the built-in Google backend; skipped")
                continue
        items.append((s.priority, i + 1, s))
    chain = base
    for _, _, item in sorted(items, key=lambda t: (t[0], t[1]), reverse=True):
        if item == "google":
            chain = google(chain)
        elif item.kind == "gemini":
            chain = GoogleLLM(models, chain, GoogleRouter(key=item.key or None))
        else:
            chain = ConfiguredLLM(item, models, chain)
    return chain
