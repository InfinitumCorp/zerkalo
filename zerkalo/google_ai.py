"""Google AI (Gemini API free tier) backend with auto/best model choice.

Uses a Google AI Studio key (GEMINI_API_KEY or GOOGLE_API_KEY; the key belongs to an AI
Studio project on the company Google account), never Vertex AI. Models are chosen at run
time from the live model list (cached ~6 h), never hard-coded: the "smart" tier prefers
gemini-4-*, newest Flash, newest Pro, gemma-4-31b-it, Flash-Lite, gemma-4-26b-a4b-it;
the "fast" tier prefers Flash-Lite, gemma-4-26b-a4b-it, gemma-4-31b-it, then Flash. On quota/geo/server errors a model is cooled down and the next ranked Google
model is tried, then the product's existing backend (``fallback``) takes over.

The Gemini API does not serve Russia and this module never routes around that: a
"User location is not supported" 400 simply cools the Google host for an hour and the
fallback chain answers. The free tier lets Google use prompts to improve its products,
so never send end-to-end-encrypted content or keys through it.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from typing import Any

from .llm import MAX_ERROR_BODY_BYTES, Role, Usage, ZerkaloLLMError, _usage, read_capped, urlopen

BASE = "https://generativelanguage.googleapis.com/v1beta"
CHAT_URL = f"{BASE}/openai/chat/completions"
MODELS_URL = f"{BASE}/models"
STATIC_FALLBACK = ["gemini-flash-latest", "gemini-flash-lite-latest"]
CACHE_SECONDS = 6 * 3600
DEFAULT_COOLDOWN = 60.0
BAD_KEY_COOLDOWN = 3600.0
GEO_COOLDOWN = 3600.0
NO_QUOTA_COOLDOWN = 24 * 3600.0
# One call fails over through at most this many models and this much request time before the
# next backend answers. The listing offers ~20 models, each request may wait REQUEST_TIMEOUT:
# an unreachable or stalling endpoint once held a single call for hours.
MAX_MODELS_PER_CALL = 8
CALL_BUDGET_SECONDS = 300.0
REQUEST_TIMEOUT = 300.0
MIN_REQUEST_TIMEOUT = 30.0


def request_timeout(spent: float) -> float:
    """Timeout for the next request of a call that has spent ``spent`` seconds in requests."""
    return min(REQUEST_TIMEOUT, max(MIN_REQUEST_TIMEOUT, CALL_BUDGET_SECONDS - spent))


def budget_left(tries: int, spent: float) -> bool:
    return tries < MAX_MODELS_PER_CALL and spent < CALL_BUDGET_SECONDS
# Models that list but must never be chosen for chat.
_EXCLUDE = re.compile(
    r"embed|tts|image|imagen|nano-banana|lyria|omni|transcribe|audio|live|robotics|computer-use"
    r"|antigravity|deep-research|customtools|aqa|veo|native|learnlm|vision",
    re.I,
)


class GoogleAPIError(RuntimeError):
    def __init__(self, status: int, body: str = "", retry_after: float | None = None):
        super().__init__(f"google api {status}: {body[:200]}")
        self.status, self.body, self.retry_after = status, body, retry_after

    @property
    def geo_blocked(self) -> bool:
        return self.status == 400 and "location is not supported" in self.body.lower()

    @property
    def no_quota(self) -> bool:
        """429 saying this key has no quota at all for the model (free tier has no Pro)."""
        b = self.body.lower()
        return self.status == 429 and ("limit: 0" in b or "check your plan and billing" in b)

    @property
    def cooldown(self) -> float:
        """24 h for a zero-quota 429; else Retry-After; else ~60 s (503 "high demand")."""
        if self.no_quota:
            return NO_QUOTA_COOLDOWN
        ra = self.retry_after
        # A Retry-After of nan/negative would never cool the model (hammering it);
        # inf or absurd values would bench it for good. Keep it within sane bounds (≤ 24 h).
        if ra is None or not math.isfinite(ra) or ra <= 0:
            return DEFAULT_COOLDOWN
        return min(ra, NO_QUOTA_COOLDOWN)


_THOUGHT = re.compile(r"^\s*<(thought|think)>[\s\S]*?</\1>\s*", re.I)
_OPEN_THOUGHT = re.compile(r"^\s*<(thought|think)>", re.I)


def strip_thoughts(text: str) -> str:
    """Drop leading <thought>/<think> blocks (Gemma 4 emits one first); then any <think> block."""
    while (m := _THOUGHT.match(text)):
        text = text[m.end():]
    if _OPEN_THOUGHT.match(text):  # never closed: the budget ran out mid-thought, so there is no answer
        return ""
    return re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.I).strip()


class ThoughtStream:
    """Streaming form of strip_thoughts: feed chunks, get clean text; buffers until the
    closing tag of a leading thought block, then passes everything through."""

    def __init__(self) -> None:
        self._buf, self._done = "", False

    def feed(self, chunk: str) -> str:
        if self._done:
            return chunk
        self._buf += chunk
        head = self._buf.lstrip().lower()
        if not head:
            return ""
        if head.startswith(("<thought>", "<think>")):
            return self._release() if _THOUGHT.match(self._buf) else ""
        if "<thought>".startswith(head) or "<think>".startswith(head):
            return ""  # might still become an opening tag
        return self._release()

    def _release(self) -> str:
        self._done, out = True, self._buf
        self._buf = ""
        return strip_thoughts(out) if out.lstrip().lower().startswith(("<thought>", "<think>")) else out

    def flush(self) -> str:
        return "" if self._done else self._release()


def api_key() -> str:
    return (os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip())  # pasted keys often end in a newline


def _version(model_id: str) -> tuple[float, ...]:
    m = re.search(r"(\d+(?:\.\d+)?)", model_id)
    return (float(m.group(1)),) if m else (0.0,)


def _size(model_id: str) -> float:
    m = re.search(r"(\d+)b\b", model_id)
    return float(m.group(1)) if m else 0.0


def _rank(ids: list[str], families: list[str]) -> list[str]:
    """Order ids by family priority, then stable-before-preview, then newest version."""
    out: list[str] = []
    for fam in families:
        hits = [i for i in ids if fam_match(i, fam)]
        hits.sort(key=lambda i: (not re.search(r"preview|exp", i), _version(i), "latest" in i), reverse=True)
        out += [h for h in hits if h not in out]
    return out


def fam_match(model_id: str, fam: str) -> bool:
    if fam in ("gemma-31b", "gemma-26b"):  # exact Gemma 4 sizes seen working on the free tier
        return model_id.startswith(f"gemma-4-{fam[-3:]}")
    if "gemini" not in model_id:
        return False
    if fam == "gemini-4":  # gemini-4-<element>: argon, carbon, hydrogen, neon (no pro/flash word)
        return model_id.startswith("gemini-4-")
    if fam == "flash-lite":
        return "flash-lite" in model_id
    if fam == "flash":
        return "flash" in model_id and "flash-lite" not in model_id
    return fam in model_id


def rank_models(listing: list[dict], tier: str) -> list[str]:
    ids = []
    for m in listing:
        methods = m.get("supportedGenerationMethods")
        # A number or null here raised TypeError outside any handler; only a real list counts.
        if not isinstance(methods, list) or "generateContent" not in methods:
            continue
        mid = str(m.get("name", "")).removeprefix("models/")
        if mid and not _EXCLUDE.search(mid):
            ids.append(mid)
    if tier == "fast":
        fams = ["flash-lite", "gemma-26b", "gemma-31b", "flash"]
    else:
        fams = ["gemini-4", "flash", "pro", "gemma-31b", "flash-lite", "gemma-26b"]
    return _rank(ids, fams)


class GoogleRouter:
    """Picks and cools down Google models. ``get(url, headers) -> dict`` is injectable."""

    def __init__(self, key: str | None = None, get: Any | None = None, clock: Any = time.monotonic):
        self.key = key if key is not None else api_key()
        self._get = get or _http_get
        self._clock = clock
        self._cache: tuple[float, list[dict]] | None = None
        self._cool: dict[str, float] = {}

    def candidates(self, tier: str) -> list[str]:
        # Stripped like the keys: a pasted trailing newline would pin a model id that never exists.
        pin = (os.environ.get("GEMINI_FAST_MODEL" if tier == "fast" else "GEMINI_SMART_MODEL") or "").strip()
        listing = self._listing()
        ranked = rank_models(listing, tier) if listing else self._static()
        order = ([pin] if pin else []) + [m for m in ranked if m != pin]
        now = self._clock()
        return [m for m in order if self._cool.get(m, 0) <= now]

    def _static(self) -> list[str]:
        raw = os.environ.get("GEMINI_MODELS_JSON")
        if raw:
            try:
                v = json.loads(raw)
                if isinstance(v, list) and all(isinstance(x, str) for x in v):
                    ids = [x.strip() for x in v if x.strip()]
                    if ids:
                        return ids
            except (ValueError, RecursionError):  # RecursionError: JSON nested thousands deep
                pass
        return list(STATIC_FALLBACK)

    def _listing(self) -> list[dict]:
        now = self._clock()
        if self._cache and now - self._cache[0] < CACHE_SECONDS:
            return self._cache[1]
        try:
            data = self._get(MODELS_URL, {"x-goog-api-key": self.key})
            raw = data.get("models") if isinstance(data, dict) else None
            # Only model objects: a stray string or null in the list crashed ranking outside any handler.
            models = [m for m in raw if isinstance(m, dict)] if isinstance(raw, list) else []
        except Exception:  # noqa: BLE001 - list failure is non-fatal; use static fallback
            models = []
        # A failed or empty listing is cached for a minute too: otherwise every call where Google is
        # unreachable repeats a blocking GET (up to its timeout) before falling back to the static list.
        self._cache = (now, models) if models else (now - CACHE_SECONDS + DEFAULT_COOLDOWN, [])
        return models

    def cool(self, model: str, seconds: float) -> None:
        self._cool[model] = self._clock() + seconds

    def cool_all(self, seconds: float) -> None:
        for fam in ("fast", "smart"):
            for m in self.candidates(fam):
                self.cool(m, seconds)


# A model listing is a small GET made on the event loop (the router is synchronous): a stalled
# endpoint must hold up every concurrent call for seconds, not for a full request timeout.
LIST_TIMEOUT = 20.0


def _http_get(url: str, headers: dict) -> dict:
    import urllib.request

    req = urllib.request.Request(url, headers=headers)
    with urlopen(req, timeout=LIST_TIMEOUT) as res:
        return json.loads(read_capped(res))


def _http_post(url: str, headers: dict, body: dict, timeout: float = REQUEST_TIMEOUT) -> dict:
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json", **headers}, method="POST")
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


class GoogleLLM:
    """Google first; ``fallback`` (the product's existing LLM) when Google cannot answer."""

    def __init__(self, models: Any, fallback: Any, router: GoogleRouter | None = None, post: Any | None = None):
        self.models = models
        self.fallback = fallback
        self.router = router or GoogleRouter()
        self._post = post or _http_post
        self._timed = post is None  # the built-in poster takes the call's remaining budget as its timeout
        self.sem = asyncio.Semaphore(models.concurrency)
        self.usage = Usage()

    @staticmethod
    def _tier(role: Role) -> str:
        return "fast" if role == "agent" else "smart"

    async def _chat(self, role: Role, messages: list[dict], response_format: dict | None, parse: Any = None) -> Any:
        """Try ranked Google models; None means every Google model failed over. A 200 with
        no usable content, or one ``parse`` rejects (JSON that misses the schema), cools
        that model and moves on to the next one, like a failed call."""
        headers = {"authorization": f"Bearer {self.router.key}"}
        clock, spent = self.router._clock, 0.0
        for tries, model in enumerate(self.router.candidates(self._tier(role))):
            if not budget_left(tries, spent):
                break  # the next backend answers; the rest of the list is not tried for this call
            body: dict[str, Any] = {"model": model, "messages": messages}
            if response_format:
                body["response_format"] = response_format
            try:
                async with self.sem:  # time queued here is not request time: only the request counts
                    t0 = clock()
                    try:
                        if self._timed:
                            out = await asyncio.to_thread(self._post, CHAT_URL, headers, body, request_timeout(spent))
                        else:
                            out = await asyncio.to_thread(self._post, CHAT_URL, headers, body)
                    finally:
                        spent += max(0.0, clock() - t0)
                if isinstance(out, dict):
                    self.usage.add(_usage(out))  # spent even if the answer is unusable
                    text = self._content(out)
                    if text:
                        return parse(text) if parse else text
                self.router.cool(model, DEFAULT_COOLDOWN)  # not a JSON object / no content: next model
            except GoogleAPIError as e:
                if e.geo_blocked:
                    self.router.cool_all(GEO_COOLDOWN)
                    return None
                # A rejected key (401/403) will not fix itself in a minute: bench for an hour, as providers.py does.
                self.router.cool(model, BAD_KEY_COOLDOWN if e.status in (401, 403) else e.cooldown)
            except Exception:  # noqa: BLE001 - timeout / transport: next model
                self.router.cool(model, DEFAULT_COOLDOWN)
        return None

    @staticmethod
    def _content(out: dict) -> str | None:
        """Clean text of the first choice; None when a 200 body carries no choices
        or no content (filtered completions, gateway quirks) so the caller fails over."""
        choices = out.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return None
        msg = choices[0].get("message")
        text = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(text, list):  # content-parts form: [{"type": "text", "text": "..."}], not its repr
            text = "".join(p["text"] for p in text if isinstance(p, dict) and isinstance(p.get("text"), str))
        return None if text is None else strip_thoughts(str(text))

    async def structured(self, system, prompt, schema, *, role, hint=None):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        fmt = {"type": "json_schema", "json_schema": {"name": "output", "schema": schema.model_json_schema()}}
        from .providers import json_from_text

        # json_from_text also accepts fenced/wrapped JSON; free models often
        # answer inside a ```json fence even with response_format set.
        out = await self._chat(role, messages, fmt, parse=lambda text: schema.model_validate(json_from_text(text)))
        if out is not None:
            return out
        return await self.fallback.structured(system, prompt, schema, role=role, hint=hint)

    async def text(self, system, messages, *, role, hint=None):
        out = await self._chat(role, [{"role": "system", "content": system}, *messages], None)
        if out is not None:
            return out
        return await self.fallback.text(system, messages, role=role, hint=hint)


def google_enabled() -> bool:
    return bool(api_key())


__all__ = ["GoogleLLM", "GoogleRouter", "GoogleAPIError", "ZerkaloLLMError", "google_enabled", "rank_models", "MAX_MODELS_PER_CALL", "CALL_BUDGET_SECONDS"]
