"""LLM backends.

``ClaudeLLM`` calls Claude through the official Anthropic SDK with structured outputs.
``MockLLM`` is a deterministic offline stand-in so the whole pipeline runs (and is tested)
without an API key or spend. Its numbers are synthetic; never treat a mock forecast as real.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel

from .config import Models
from .schemas import (
    AgentAction,
    ForecastReport,
    PersonaBatch,
    PersonaDraft,
    Segment,
    Stakeholder,
    WorldModel,
    clamp,
)

T = TypeVar("T", bound=BaseModel)
Role = Literal["agent", "analyst"]


# A model answer is a few hundred KB at most. A misbehaving or hostile server (the URLs are
# user-configurable) streaming without end must not be read whole into memory.
MAX_RESPONSE_BYTES = 32 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 64 * 1024


def read_capped(res, limit: int = MAX_RESPONSE_BYTES) -> bytes:
    """Read an HTTP response body, refusing one larger than ``limit`` bytes."""
    data = res.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"response body larger than {limit} bytes; refusing it")
    return data


def urlopen(req, timeout: float):
    """urllib.request.urlopen, except that a redirect to another origin (scheme, host or port)
    carries no credentials: urllib copies every request header, the API key included, to
    wherever a 301/302/303 points, and the model-server URLs here are user-configurable."""
    import urllib.request
    from urllib.parse import urlsplit

    class _Redirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            new = super().redirect_request(req, fp, code, msg, headers, newurl)
            if new is not None:
                old, nxt = urlsplit(req.full_url), urlsplit(new.full_url)
                if (old.scheme.lower(), old.netloc.lower()) != (nxt.scheme.lower(), nxt.netloc.lower()):
                    for h in list(new.headers):
                        if h.lower() not in {"accept", "user-agent"}:
                            del new.headers[h]
                    new.unredirected_hdrs.clear()
            return new

    return urllib.request.build_opener(_Redirect).open(req, timeout=timeout)


def key_sent_in_clear(url: str) -> bool:
    """True when a request to ``url`` would carry its API key unencrypted off this machine:
    plain http to anything but localhost / a loopback address."""
    import ipaddress
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").rstrip(".")
    except ValueError:  # not a URL the request can be sent to either
        return False
    if parts.scheme.lower() != "http" or host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:  # a host name
        return True
    return not (ip.is_loopback or ip.is_unspecified)


class ZerkaloLLMError(RuntimeError):
    pass


async def gather_or_cancel(*coros):
    """``asyncio.gather``, but the first failure (or a cancellation) also stops the other calls.

    Plain gather leaves them running: in a caller whose event loop lives on, every queued model
    call would still be sent, and billed, for a result nobody reads."""
    tasks = [asyncio.ensure_future(c) for c in coros]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)  # let them unwind before the caller goes on
        raise


class LLM(Protocol):
    async def structured(self, system: str, prompt: str, schema: type[T], *, role: Role, hint: dict | None = None) -> T: ...
    async def text(self, system: str, messages: list[dict], *, role: Role, hint: dict | None = None) -> str: ...


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, u: Any) -> None:
        self.calls += 1
        self.input_tokens += getattr(u, "input_tokens", 0) or 0
        self.output_tokens += getattr(u, "output_tokens", 0) or 0


# ---------------------------------------------------------------------------- Claude

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# These answer 400 to `effort`: every agent call failed and the run stopped as "model unreachable".
NO_EFFORT = ("claude-haiku-4", "claude-sonnet-4-5", "claude-sonnet-4-0", "claude-sonnet-4-2025",
             "claude-opus-4-0", "claude-opus-4-1", "claude-opus-4-2025", "claude-3")
# The models with a server-side retry for a refused request. Asking any other for one risks a 400.
FALLBACK_MODELS = ("claude-fable-5", "claude-mythos-5", "claude-opus-5", "claude-sonnet-5-5")


def request_options(model: str, effort: str) -> dict:
    """The per-model extras of a request: effort, and the server-side retry of a refused one."""
    options: dict[str, Any] = {}
    if not model.startswith(NO_EFFORT):
        options["output_config"] = {"effort": effort}
    if model.startswith(FALLBACK_MODELS):
        options |= {"betas": [FALLBACK_BETA], "fallbacks": "default"}
    return options


def _auth_error(e: TypeError) -> Exception:
    """The Anthropic SDK raises a bare TypeError when no credentials resolve; say what to do instead."""
    if "authentication" not in str(e).lower():
        return e
    return ZerkaloLLMError(
        "no Claude credentials found: set ANTHROPIC_API_KEY (or run `ant auth login`), "
        "set GEMINI_API_KEY for the free Gemini tier, point ZERKALO_OPEN_WEIGHTS_URL at a local "
        "model server, or add --mock for an offline rehearsal")


class ClaudeLLM:
    """Claude via the Anthropic SDK. Credentials resolve from the environment
    (ANTHROPIC_API_KEY, or an `ant auth login` profile)."""

    def __init__(self, models: Models, client: Any | None = None):
        import anthropic

        self._anthropic = anthropic
        self.models = models
        import os

        # A key pasted with a trailing newline makes every request fail as a vague
        # "connection error" (invalid header); strip it. Unset: the SDK resolves a profile.
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        self.client = client or anthropic.AsyncAnthropic(max_retries=4, **({"api_key": key} if key else {}))
        self.sem = asyncio.Semaphore(models.concurrency)
        self.usage = Usage()

    def _cfg(self, role: Role) -> tuple[str, str]:
        if role == "agent":
            return self.models.agent, self.models.agent_effort
        return self.models.analyst, self.models.analyst_effort

    async def structured(self, system, prompt, schema, *, role, hint=None):
        model, effort = self._cfg(role)
        a = self._anthropic
        async with self.sem:
            try:
                resp = await self.client.beta.messages.parse(
                    model=model,
                    max_tokens=16000,
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                    output_format=schema,
                    **request_options(model, effort),
                )
            except a.RateLimitError as e:
                raise ZerkaloLLMError(f"rate limited after retries: {e}") from e
            except a.BadRequestError as e:
                raise ZerkaloLLMError(f"bad request ({model}): {e}") from e
            except a.APIStatusError as e:
                raise ZerkaloLLMError(f"API error {e.status_code}: {e}") from e
            except a.APIConnectionError as e:
                raise ZerkaloLLMError(f"connection error: {e}") from e
            except a.APIError as e:  # e.g. a response body the SDK could not validate
                raise ZerkaloLLMError(f"API error: {e}") from e
            except ValueError as e:  # pydantic ValidationError / bad JSON: output did not fit the schema
                raise ZerkaloLLMError(f"structured output did not match {schema.__name__}: {str(e)[:300]}") from e
            except TypeError as e:
                raise _auth_error(e) from e
        self.usage.add(resp.usage)
        if resp.stop_reason == "refusal":
            raise ZerkaloLLMError(f"model declined ({getattr(resp.stop_details, 'category', None)})")
        if resp.parsed_output is None:
            raise ZerkaloLLMError(f"no structured output (stop_reason={resp.stop_reason})")
        return resp.parsed_output

    async def text(self, system, messages, *, role, hint=None):
        model, effort = self._cfg(role)
        a = self._anthropic
        async with self.sem:
            try:
                resp = await self.client.beta.messages.create(
                    model=model,
                    max_tokens=16000,
                    system=system,
                    messages=messages,
                    **request_options(model, effort),
                )
            except a.APIStatusError as e:
                raise ZerkaloLLMError(f"API error {e.status_code}: {e}") from e
            except a.APIConnectionError as e:
                raise ZerkaloLLMError(f"connection error: {e}") from e
            except a.APIError as e:
                raise ZerkaloLLMError(f"API error: {e}") from e
            except TypeError as e:
                raise _auth_error(e) from e
        self.usage.add(resp.usage)
        if resp.stop_reason == "refusal":
            raise ZerkaloLLMError("model declined")
        out = "".join(b.text for b in resp.content if b.type == "text")
        if not out.strip():  # e.g. the token budget spent before any text: an error, not a blank answer
            raise ZerkaloLLMError(f"empty answer (stop_reason={resp.stop_reason})")
        return out


def _choice_text(out: dict) -> str:
    """Message content of the first choice. Raises ZerkaloLLMError when a 200 body
    carries no choices / no content (filtered completions, gateway quirks), so
    callers fail over or fall back instead of crashing on an IndexError."""
    choices = out.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ZerkaloLLMError(f"model server returned no choices: {str(out)[:200]}")
    msg = choices[0].get("message")
    content = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(content, list):  # content-parts form: [{"type": "text", "text": "..."}], not its repr
        content = "".join(p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    if content is None:
        raise ZerkaloLLMError(f"model server returned no message content: {str(out)[:200]}")
    return str(content)


# ---------------------------------------------------------------------------- Open weights

MAX_REASON_CHARS = 200


def _server_reason(body: str, key: str) -> str:
    """``": <what the server said>"`` from an error body, on one line and short; "" when it said nothing."""
    try:
        data = json.loads(body)
        error = data.get("error", data)
        said = error if isinstance(error, str) else error["message"]
        if not isinstance(said, str):
            said = body
    except (ValueError, RecursionError, AttributeError, KeyError, TypeError):  # not the usual JSON shape
        said = body
    if key:  # some servers echo the token they refused; cut after this, so no part of it survives
        said = said.replace(key, "[key]")
    said = " ".join(said.split())
    if len(said) > MAX_REASON_CHARS:
        said = said[:MAX_REASON_CHARS - 1] + "…"
    return f": {said}" if said else ""

OPEN_WEIGHTS_URL = "http://localhost:11434/v1"


class OpenWeightsLLM:
    """Keyless open-weight models over any OpenAI-compatible server the operator
    runs: Ollama (default), llama.cpp, vLLM, LM Studio. No API key is needed or
    sent. Model names come from the scenario's ``Models`` (``agent``/``analyst``
    are server model ids, e.g. ``qwen3:8b``). Reasoning models' inlined
    ``<think>`` blocks are stripped, as with the prediction backends."""

    def __init__(self, models: Models, url: str | None = None, post: Any | None = None):
        import os

        self.models = models
        self.url = (url or os.environ.get("ZERKALO_OPEN_WEIGHTS_URL", "").strip() or OPEN_WEIGHTS_URL).rstrip("/")
        self._key = os.environ.get("ZERKALO_OPEN_WEIGHTS_KEY", "").strip()
        if self._key and key_sent_in_clear(self.url):
            import sys

            from .terminal import emit

            emit("zerkalo: ZERKALO_OPEN_WEIGHTS_KEY will be sent unencrypted (ZERKALO_OPEN_WEIGHTS_URL "
                 "is plain http to another machine); use https", file=sys.stderr)
        # POST json -> json. Injectable for tests; default uses urllib in a thread.
        self._post = post or self._post_json
        self.sem = asyncio.Semaphore(models.concurrency)
        self.usage = Usage()

    def _cfg(self, role: Role) -> str:
        return self.models.agent if role == "agent" else self.models.analyst

    def _post_json(self, path: str, body: dict) -> dict:
        import json as _json
        import urllib.error
        import urllib.request

        # urllib also speaks file:// and ftp://; only an HTTP(S) model server is meant here,
        # and the optional bearer key must never go anywhere else.
        if not self.url.lower().startswith(("http://", "https://")):
            raise ValueError(f"ZERKALO_OPEN_WEIGHTS_URL must start with http:// or https:// (got {self.url[:80]!r})")
        from .provider_config import _latin1

        if not _latin1(self._key):  # otherwise a bare "'latin-1' codec can't encode" naming no setting
            raise ValueError("ZERKALO_OPEN_WEIGHTS_KEY has characters an HTTP header cannot carry "
                             "(e.g. a smart quote pasted with the key); copy the key again")
        req = urllib.request.Request(
            f"{self.url}{path}",
            data=_json.dumps(body).encode(),
            headers={"content-type": "application/json", **({"authorization": f"Bearer {self._key}"} if self._key else {})},
            method="POST",
        )
        try:
            with urlopen(req, timeout=600) as res:
                return _json.loads(read_capped(res))
        except urllib.error.HTTPError as e:
            # "HTTP Error 404: Not Found" alone hides what the server said, e.g. which model is missing.
            try:
                said = e.read(MAX_ERROR_BODY_BYTES).decode("utf-8", "replace")
            except Exception:  # noqa: BLE001 - the status is still worth reporting
                said = ""
            finally:
                e.close()
            raise RuntimeError(f"HTTP {e.code} {e.reason}{_server_reason(said, self._key)}") from None

    async def _chat(self, model: str, messages: list[dict], response_format: dict | None = None) -> dict:
        body: dict[str, Any] = {"model": model, "max_tokens": 16000, "messages": messages}
        if response_format:
            body["response_format"] = response_format
        async with self.sem:
            try:
                out = await asyncio.to_thread(self._post, "/chat/completions", body)
            except Exception as e:  # noqa: BLE001 - surface any transport/server failure as ours
                raise ZerkaloLLMError(f"open-weight model server error: {e}") from e
        if not isinstance(out, dict):
            raise ZerkaloLLMError(f"open-weight model server returned a non-object body: {str(out)[:200]}")
        return out

    @staticmethod
    def _answer(text: Any) -> str:
        from .google_ai import strip_thoughts  # also drops leading <thought> blocks and an unclosed one

        return strip_thoughts("" if text is None else str(text))

    async def structured(self, system, prompt, schema, *, role, hint=None):
        model = self._cfg(role)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        out = await self._chat(model, messages, {"type": "json_schema", "json_schema": {"name": "output", "schema": schema.model_json_schema()}})
        self.usage.add(_usage(out))
        text = self._answer(_choice_text(out))
        try:
            # json_from_text also accepts fenced/wrapped JSON; some servers drop
            # response_format and models answer inside a ```json fence anyway.
            from .providers import json_from_text

            return schema.model_validate(json_from_text(text))
        except Exception as e:  # noqa: BLE001
            raise ZerkaloLLMError(f"open-weight model returned no valid {schema.__name__} JSON: {e}") from e

    async def text(self, system, messages, *, role, hint=None):
        model = self._cfg(role)
        out = await self._chat(model, [{"role": "system", "content": system}, *messages])
        self.usage.add(_usage(out))
        answer = self._answer(_choice_text(out))
        if not answer:  # e.g. a reasoning model that spent its budget inside <think>: an error, as with Claude
            raise ZerkaloLLMError("open-weight model returned an empty answer")
        return answer


def _usage(out: dict) -> Any:
    """A usage object shaped like the Anthropic SDK's, for Usage.add()."""
    from types import SimpleNamespace

    usage = out.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    # Servers send null, strings or floats here; token counts are bookkeeping, never fatal.
    count = lambda k: usage[k] if isinstance(usage.get(k), int) and not isinstance(usage[k], bool) and usage[k] > 0 else 0
    return SimpleNamespace(input_tokens=count("prompt_tokens"), output_tokens=count("completion_tokens"))


# ---------------------------------------------------------------------------- Mock

FIRST = ["Anna", "Ivan", "Olga", "Dmitri", "Elena", "Sergei", "Maria", "Pavel", "Irina", "Alexei",
         "Natalia", "Mikhail", "Sofia", "Artem", "Daria", "Nikolai", "Ksenia", "Yuri", "Vera", "Oleg"]
LAST = ["Ivanova", "Petrov", "Smirnova", "Kuznetsov", "Popova", "Volkov", "Sokolova", "Lebedev",
        "Kozlova", "Novikov", "Morozova", "Orlov", "Fedorova", "Zaitsev", "Belova", "Gusev"]
JOBS = ["teacher", "engineer", "student", "nurse", "small-business owner", "retiree", "IT developer",
        "driver", "accountant", "designer", "journalist", "civil servant"]
CITIES = ["Moscow", "Saint Petersburg", "Kazan", "Novosibirsk", "Yekaterinburg", "Nizhny Novgorod"]


def _rng(*parts: Any) -> random.Random:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def premise_strength(text: str) -> float:
    """Mock-only: a stable pseudo 'persuasiveness' for a premise text, in [0.25, 0.85]."""
    return 0.25 + 0.6 * _rng("premise", text).random()


@dataclass
class MockLLM:
    seed: int = 7
    usage: Usage = field(default_factory=Usage)

    async def structured(self, system, prompt, schema, *, role, hint=None):
        self.usage.calls += 1
        hint = hint or {}
        r = _rng(self.seed, schema.__name__, prompt)
        if schema is WorldModel:
            segs = hint.get("segments") or [
                {"name": "Urban professionals", "share": 0.35, "description": "", "baseline_stance": 0.1, "susceptibility": 0.5},
                {"name": "Pensioners", "share": 0.25, "description": "", "baseline_stance": -0.2, "susceptibility": 0.35},
                {"name": "Students", "share": 0.2, "description": "", "baseline_stance": 0.0, "susceptibility": 0.7},
                {"name": "Regional workers", "share": 0.2, "description": "", "baseline_stance": -0.1, "susceptibility": 0.45},
            ]
            return WorldModel(
                summary=f"[mock] Synthetic world for: {hint.get('proposition', 'scenario')}",
                key_facts=["[mock] fact derived from seed material"],
                stakeholders=[Stakeholder(name="Public", role="audience", likely_position="mixed")],
                fault_lines=["[mock] cost vs. benefit", "[mock] trust in the messenger"],
                segments=[Segment(**s) for s in segs],
            )
        if schema is PersonaBatch:
            n = hint.get("n", 5)
            base = hint.get("baseline_stance", 0.0)
            return PersonaBatch(personas=[
                PersonaDraft(
                    name=f"{r.choice(FIRST)} {r.choice(LAST)}", age=r.randint(18, 78),
                    occupation=r.choice(JOBS), city=r.choice(CITIES),
                    bio="[mock] persona", values=["family", "stability"], media_diet=["Telegram"],
                    stance=clamp(base + r.gauss(0, 0.35)), certainty=round(r.uniform(0.2, 0.9), 2), voice="plain",
                ) for _ in range(n)
            ])
        if schema is AgentAction:
            s, fm, cert = hint.get("stance", 0.0), hint.get("feed_mean", 0.0), hint.get("certainty", 0.5)
            pull = 0.35 * (fm - s) * (1 - cert)
            if hint.get("premise_in_feed"):
                pull += 0.25 * hint.get("premise_strength", 0.5) * (hint.get("premise_stance", 0.8) - s) * (1 - cert * 0.6)
            new = clamp(s + pull + r.gauss(0, 0.03))
            ids = hint.get("feed_ids") or []
            roll = r.random()
            if roll < 0.25:
                act, tgt, txt = "post", None, f"[mock] My view on this: {'for' if new > 0 else 'against'}."
            elif roll < 0.45 and ids:
                act, tgt, txt = "repost", r.choice(ids), None
            elif roll < 0.6 and ids:
                act, tgt, txt = "comment", r.choice(ids), "[mock] Not convinced." if new < 0 else "[mock] Agreed."
            elif roll < 0.8 and ids:
                act, tgt, txt = "like", r.choice(ids), None
            else:
                act, tgt, txt = "ignore", None, None
            return AgentAction(action=act, target_post_id=tgt, text=txt, new_stance=new, reasoning="[mock]")
        if schema is ForecastReport:
            m = hint.get("metrics", {})
            return ForecastReport(
                headline=f"[mock] Support moves to {m.get('final_support', 0):.0%}",
                predicted_outcome=f"[mock] {m.get('final_support', 0):.0%} support, {m.get('final_oppose', 0):.0%} oppose.",
                confidence="low",
                key_drivers=["[mock] reach of the source", "[mock] high-influence early adopters"],
                resistant_groups=["[mock] most certain segment"],
                tipping_points=[f"[mock] round {m.get('tipping_round', '?')}"],
                risks=["[mock] backlash among opponents"],
                recommended_adjustments=["[mock] seed through trusted local voices"],
                narrative="This is a **mock** report generated offline. Run without `--mock` for a real forecast.",
            )
        raise ZerkaloLLMError(f"MockLLM has no generator for {schema.__name__}")

    async def text(self, system, messages, *, role, hint=None):
        self.usage.calls += 1
        last = messages[-1]["content"] if messages else ""
        name = (hint or {}).get("name", "Agent")
        stance = (hint or {}).get("stance", 0.0)
        view = "I'm broadly in favour" if stance > 0.2 else "I'm against it" if stance < -0.2 else "I haven't made up my mind"
        return f"[mock {name}] You asked: “{last[:80]}”. {view}."


def _chosen_backend() -> tuple[str, bool]:
    """(what ZERKALO_LLM pins, or "", whether the backend at the end of the chain is open-weights)."""
    import os

    # Normalised and checked: "Open-Weights" or a pasted trailing newline used to fall
    # through to Claude silently — the paid backend the user was trying to avoid.
    explicit = (os.environ.get("ZERKALO_LLM") or "").strip().lower()
    if explicit not in ("", "google", "open-weights", "claude"):
        raise ZerkaloLLMError(f"ZERKALO_LLM must be google, open-weights or claude (got {explicit[:40]!r})")
    open_weights = explicit == "open-weights" or (
        explicit != "claude" and bool((os.environ.get("ZERKALO_OPEN_WEIGHTS_URL") or "").strip()))
    return explicit, open_weights


def backend_order() -> list[str]:
    """Who a run would ask, first to last, as the environment is set up now: ``make_llm``'s chain by
    name, worked out without building any client (``zerkalo check`` needs no credentials)."""
    from .google_ai import api_key, google_enabled
    from .provider_config import GOOGLE_PRIORITY, _latin1, load_specs

    explicit, open_weights = _chosen_backend()
    base = "open-weights" if open_weights else "claude"
    if explicit not in ("", "google"):
        return [base]
    ahead = [(GOOGLE_PRIORITY, 0, "google")] if google_enabled() and _latin1(api_key()) else []
    for i, s in enumerate(load_specs()):
        if (s.api_key_env and not s.key) or not _latin1(s.key):
            continue
        ahead.append((s.priority, i + 1, "google" if s.kind == "gemini" else s.name))
    return [name for _, _, name in sorted(ahead)] + [base]


def make_llm(models: Models, mock: bool, seed: int = 7) -> LLM:
    """The offline mock with --mock; otherwise the keyless open-weight server when its
    URL is set (or ZERKALO_LLM=open-weights forces it), else Claude. With no Claude
    credentials the first call raises a ZerkaloLLMError explaining the options."""
    if mock:
        return MockLLM(seed=seed)
    explicit, open_weights = _chosen_backend()
    base: LLM = OpenWeightsLLM(models) if open_weights else ClaudeLLM(models)
    # Google's free Gemini tier goes first whenever a key is set (ZERKALO_LLM pins
    # an explicit backend and wins); configured providers (AI_PROVIDERS_JSON /
    # AI_PROVIDERS_FILE) slot in by priority; the backend above is the last resort.
    from .google_ai import GoogleLLM, google_enabled
    from .provider_config import load_specs
    from .providers import build_chain

    if explicit not in ("", "google"):
        return base
    use_google = google_enabled()
    if use_google:
        from .google_ai import api_key
        from .provider_config import _latin1

        if not _latin1(api_key()):  # no HTTP header can carry it: every Google call failed over silently
            import sys

            print("zerkalo: GEMINI_API_KEY/GOOGLE_API_KEY has characters an HTTP header cannot carry; "
                  "Google skipped", file=sys.stderr)
            use_google = False
    return build_chain(base, models, load_specs(), (lambda nxt: GoogleLLM(models, nxt)) if use_google else None)
