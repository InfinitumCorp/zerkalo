"""Configurable LLM providers (AI_PROVIDERS_JSON): parsing, ordering, adapters, failover. Mocked HTTP only."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import BaseModel

from zerkalo.config import Models
from zerkalo.google_ai import GoogleAPIError
from zerkalo.provider_config import load_specs, parse_specs
from zerkalo.providers import ConfiguredLLM, build_chain

M = Models()
OPENAI = {"name": "mistral", "kind": "openai", "baseUrl": "https://api.mistral.ai/v1/", "apiKeyEnv": "MISTRAL_API_KEY",
          "smart": ["big"], "fast": ["small"], "priority": 20}
ANTH = {"name": "claude", "kind": "anthropic", "baseUrl": "https://api.anthropic.com/v1", "apiKeyEnv": "ANTHROPIC_API_KEY",
        "smart": ["c-big"], "fast": "auto"}


class Note(BaseModel):
    headline: str


class Base:
    def __init__(self):
        self.calls = 0

    async def text(self, system, messages, *, role, hint=None):
        self.calls += 1
        return "base"

    async def structured(self, system, prompt, schema, *, role, hint=None):
        self.calls += 1
        return schema(headline="base")


def spec(raw, monkeypatch, key="secret-k"):
    monkeypatch.setenv(raw.get("apiKeyEnv") or "UNUSED_VAR", key)
    return parse_specs(json.dumps([raw]))[0]


def test_parse_valid_and_bad_entries_skipped_with_one_warning():
    warns = []
    out = parse_specs(json.dumps([OPENAI, {"name": "x", "kind": "weird"}, "nope", {**ANTH, "enabled": False}, ANTH]), warns.append)
    assert [s.name for s in out] == ["mistral", "claude"] and len(warns) == 2
    assert out[0].base_url == "https://api.mistral.ai/v1" and out[0].priority == 20 and out[1].fast == "auto"
    assert parse_specs("not json", warns.append) == [] and len(warns) == 3


def test_literal_keys_rejected_and_never_logged():
    warns = []
    bad = [{**OPENAI, "apiKey": "sk-LIVE123"}, {**OPENAI, "apiKeyEnv": "sk-LIVE123"},
           {**OPENAI, "headers": {"Authorization": "Bearer sk-LIVE123"}}, {**OPENAI, "headers": {"x-api-key": "sk-LIVE123"}}]
    assert parse_specs(json.dumps(bad), warns.append) == [] and len(warns) == 4
    assert not any("LIVE123" in w for w in warns)


def test_pasted_whitespace_in_urls_model_ids_and_file_path_is_stripped(tmp_path):
    entry = {"name": "local", "kind": "openai", "baseUrl": " HTTPS://m.example/v1/ \n",
             "smart": ["big-model\n"], "fast": [" small "]}
    (spec,) = parse_specs(json.dumps([entry]))
    assert spec.base_url == "HTTPS://m.example/v1"
    assert spec.smart == ["big-model"] and spec.fast == ["small"]
    warned = []
    assert parse_specs(json.dumps([{**entry, "fast": ["  "]}]), warned.append) == []
    assert warned and "fast" in warned[0]
    f = tmp_path / "p.json"
    f.write_text(json.dumps([entry]), encoding="utf-8")
    assert [s.name for s in load_specs({"AI_PROVIDERS_FILE": f"{f}\r\n"})] == ["local"]


@pytest.mark.parametrize("url, why", [
    ("https://api.example.com /v1", "spaces"), ("http://user:hunter2@api.example.com/v1", "user:password"),
    ("http://api.example.com:99999/v1", "port"), ("http://api.example.com:abc/v1", "port"), ("http://:8080/v1", "host"),
])
def test_bad_base_url_refused_at_load_not_mid_run(url, why):
    warns: list[str] = []
    assert parse_specs(json.dumps([{**OPENAI, "baseUrl": url}]), warns.append) == []
    assert len(warns) == 1 and why in warns[0] and "hunter2" not in warns[0]


def test_ipv6_and_localhost_base_urls_accepted():
    for url in ("http://[::1]:11434/v1", "http://localhost:11434/v1"):
        assert parse_specs(json.dumps([{**OPENAI, "baseUrl": url}]))[0].base_url == url


def test_enabled_must_be_a_real_boolean():
    warns: list[str] = []
    assert parse_specs(json.dumps([{**OPENAI, "enabled": "false"}]), warns.append) == []
    assert "enabled must be true or false" in warns[0]
    assert [s.name for s in parse_specs(json.dumps([{**OPENAI, "enabled": None}, {**ANTH, "enabled": True}]))] == ["mistral", "claude"]


def test_unknown_fields_are_named_not_silently_ignored():
    warns: list[str] = []
    (got,) = parse_specs(json.dumps([{**OPENAI, "smrt": ["x"]}]), warns.append)
    assert got.name == "mistral" and warns == ["AI provider entry 0 (mistral): unknown field(s) ignored: smrt"]
    warns.clear()
    typo = {k: v for k, v in OPENAI.items() if k != "baseUrl"} | {"base_url": OPENAI["baseUrl"]}
    assert parse_specs(json.dumps([typo]), warns.append) == []
    assert "baseUrl" in warns[0] and "unknown field(s): base_url" in warns[0]
    warns.clear()
    assert parse_specs(json.dumps([{**OPENAI, "BaseURL": "https://x.example/v1"}]), warns.append)[0].base_url == OPENAI["baseUrl"].rstrip("/")
    assert warns == ["AI provider entry 0 (mistral): unknown field(s) ignored: BaseURL"]


def test_load_specs_from_env_and_file(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps([ANTH]))
    got = load_specs({"AI_PROVIDERS_JSON": json.dumps([OPENAI]), "AI_PROVIDERS_FILE": str(f)})
    assert [s.name for s in got] == ["mistral", "claude"]
    assert load_specs({"AI_PROVIDERS_FILE": str(tmp_path / "missing.json")}, lambda m: None) == []


def test_load_specs_duplicate_name_keeps_first_and_warns(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps([dict(OPENAI, name="MISTRAL", priority=5), ANTH]))
    msgs: list[str] = []
    got = load_specs({"AI_PROVIDERS_JSON": json.dumps([OPENAI, OPENAI]), "AI_PROVIDERS_FILE": str(f)}, msgs.append)
    assert [s.name for s in got] == ["mistral", "claude"] and got[0].priority == OPENAI["priority"]
    assert len(msgs) == 2 and all("defined more than once" in m for m in msgs)


def test_priority_order_google_first_base_last(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    early = {**OPENAI, "name": "early", "priority": 5}
    late = {**OPENAI, "name": "late", "priority": 99}
    mid = {**OPENAI, "name": "mid", "priority": 20}
    specs = parse_specs(json.dumps([late, mid, early]))
    base = Base()
    from zerkalo.google_ai import GoogleLLM

    chain, names = build_chain(base, M, specs, lambda nxt: GoogleLLM(M, nxt)), []
    while chain is not base:
        names.append(getattr(chain, "spec", None) and chain.spec.name or "google")
        chain = chain.fallback
    assert names == ["early", "google", "mid", "late"]


def test_provider_without_its_key_is_skipped(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    base = Base()
    assert build_chain(base, M, parse_specs(json.dumps([OPENAI]))) is base


def test_openai_adapter_request_and_structured(monkeypatch):
    sent = []

    def post(url, headers, body):
        sent.append((url, headers, body))
        return {"choices": [{"message": {"content": '{"headline": "hi"}'}}], "usage": {"prompt_tokens": 2, "completion_tokens": 3}}

    llm = ConfiguredLLM(spec(OPENAI, monkeypatch), M, Base(), post=post)
    assert asyncio.run(llm.structured("sys", "p", Note, role="agent")).headline == "hi"
    url, headers, body = sent[0]
    assert url == "https://api.mistral.ai/v1/chat/completions" and headers["authorization"] == "Bearer secret-k"
    assert body["model"] == "small" and body["messages"][0] == {"role": "system", "content": "sys"} and "response_format" in body
    assert llm.usage.input_tokens == 2 and llm.usage.output_tokens == 3


def test_anthropic_adapter_headers_and_message_mapping(monkeypatch):
    sent = []

    def post(url, headers, body):
        sent.append((url, headers, body))
        return {"content": [{"type": "text", "text": "```json\n{\"headline\": \"a\"}\n```"}], "usage": {"input_tokens": 4, "output_tokens": 5}}

    listed = []
    llm = ConfiguredLLM(spec(ANTH, monkeypatch), M, Base(), post=post, get=lambda u, h: listed.append(u) or {"data": [{"id": "claude-haiku-x"}, {"id": "claude-big"}]})
    assert asyncio.run(llm.text("sys", [{"role": "user", "content": "q"}], role="analyst")) .startswith("```")
    out = asyncio.run(llm.structured("sys", "q", Note, role="analyst"))
    url, headers, body = sent[-1]
    assert out.headline == "a" and url.endswith("/messages") and headers["x-api-key"] == "secret-k"
    assert headers["anthropic-version"] and body["model"] == "c-big" and "JSON" in body["system"]
    assert body["messages"] == [{"role": "user", "content": "q"}] and llm.usage.output_tokens == 10
    assert llm.candidates("agent")[0] == "claude-haiku-x"  # "auto": discovered, small first for agents
    assert listed == ["https://api.anthropic.com/v1/models?limit=1000"]  # default page is only 20 models


def test_failover_custom_to_next_provider_and_24h_cooldown(monkeypatch):
    now = [0.0]
    calls = []

    def post(url, headers, body):
        calls.append(body["model"])
        raise GoogleAPIError(429, "quota exceeded, check your plan and billing")

    nxt = Base()
    llm = ConfiguredLLM(spec(OPENAI, monkeypatch), M, nxt, post=post, clock=lambda: now[0])
    assert asyncio.run(llm.text("s", [], role="agent")) == "base" and nxt.calls == 1 and calls == ["small"]
    assert asyncio.run(llm.text("s", [], role="agent")) == "base" and calls == ["small"]  # cooled, not retried
    now[0] = 86400 + 1
    assert llm.candidates("agent") == ["small"]


def test_503_cools_a_minute_and_bad_json_falls_through(monkeypatch):
    llm = ConfiguredLLM(spec(OPENAI, monkeypatch), M, Base(), post=lambda u, h, b: {"choices": [{"message": {"content": "no json"}}]})
    assert asyncio.run(llm.structured("s", "p", Note, role="analyst")).headline == "base"
    assert GoogleAPIError(503, "high demand").cooldown == 60


def test_empty_200_body_fails_over_not_empty_string(monkeypatch):
    """A 200 with no usable content (empty choices / blank text) must fail over to the
    next model and then the fallback, never return an empty string (matches GoogleLLM)."""
    from zerkalo.providers import ConfiguredLLM

    tried = []

    def post(url, headers, body):
        tried.append(body["model"])
        return {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    nxt = Base()
    no_content = ConfiguredLLM(spec(OPENAI, monkeypatch), M, nxt, post=post)
    assert asyncio.run(no_content.text("s", [{"role": "user", "content": "q"}], role="agent")) == "base"
    assert asyncio.run(no_content.structured("s", "q", Note, role="agent")).headline == "base"
    # the empty-200 model is cooled down after the first failure, so structured() never
    # retries it and both go straight to the fallback; nothing returned an empty string
    assert nxt.calls == 2 and tried == ["small"]

    # blank (non-empty) content string is also treated as empty content
    tried.clear()
    blank = ConfiguredLLM(spec(OPENAI, monkeypatch), M, Base(),
                          post=lambda u, h, b: tried.append("blank") or {"choices": [{"message": {"content": "  "}}]})
    assert asyncio.run(blank.text("s", [{"role": "user", "content": "q"}], role="agent")) == "base"
    assert tried == ["blank"]


def test_json_from_text_finds_object_in_prose_with_braces():
    from zerkalo.providers import json_from_text

    # valid JSON followed by prose that itself contains a closing brace
    assert json_from_text('{"c": 3} trailing words }') == {"c": 3}
    # prose braces before the real answer
    assert json_from_text("text { with brace then {\"b\": 2}") == {"b": 2}
    # fenced and plain still parse; nested objects survive
    assert json_from_text('```json\n{"a": 1}\n```') == {"a": 1}
    assert json_from_text("Sure! {'no': 1}".replace("'", '"')) == {"no": 1}
    assert json_from_text('{"a": {"b": [1, 2]}} extra') == {"a": {"b": [1, 2]}}
    import pytest

    with pytest.raises(ValueError):
        json_from_text("noise, no object here")


def test_non_finite_or_bool_priority_rejected_and_non_utf8_file_ignored(tmp_path):
    msgs = []
    bad = [{**OPENAI, "name": n, "priority": p} for n, p in (("a", "nan"), ("b", "1e999"), ("c", True))]
    assert parse_specs(json.dumps(bad), msgs.append) == []
    assert len(msgs) == 3 and all("priority" in m for m in msgs)
    f = tmp_path / "providers.json"
    f.write_bytes(bytes([0xFF, 0xFE, 0x5B]))
    msgs.clear()
    assert load_specs({"AI_PROVIDERS_FILE": str(f)}, msgs.append) == []
    assert msgs == ["AI_PROVIDERS_FILE unreadable; ignored"]


def test_claude_schema_mismatch_and_sdk_errors_become_llm_errors():
    import asyncio

    import pytest
    import anthropic
    try:  # anthropic 2.x builds its errors on httpx2; a fresh install has no plain httpx at all
        import httpx2 as httpx
    except ImportError:
        import httpx
    from pydantic import BaseModel

    from zerkalo.config import Models
    from zerkalo.llm import ClaudeLLM, ZerkaloLLMError

    class Out(BaseModel):
        x: int

    class Beta:
        def __init__(self, exc):
            self.exc = exc
            self.messages = self

        async def parse(self, **_):
            raise self.exc

        async def create(self, **_):
            raise self.exc

    def llm(exc):
        client = type("C", (), {})()
        client.beta = Beta(exc)
        return ClaudeLLM(Models(), client=client)

    try:
        Out(x="nope")
    except ValueError as e:
        bad_output = e
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    sdk_err = anthropic.APIResponseValidationError(httpx.Response(200, request=req), None)
    for exc in (bad_output, sdk_err):
        with pytest.raises(ZerkaloLLMError):
            asyncio.run(llm(exc).structured("s", "p", Out, role="agent"))
    with pytest.raises(ZerkaloLLMError):
        asyncio.run(llm(sdk_err).text("s", [{"role": "user", "content": "hi"}], role="agent"))
    # No credentials: the SDK raises a bare TypeError; it must become a clear, actionable LLM error.
    no_auth = TypeError('"Could not resolve authentication method. Expected one of api_key, auth_token"')
    with pytest.raises(ZerkaloLLMError, match="ANTHROPIC_API_KEY"):
        asyncio.run(llm(no_auth).structured("s", "p", Out, role="agent"))
    with pytest.raises(ZerkaloLLMError, match="--mock"):
        asyncio.run(llm(no_auth).text("s", [{"role": "user", "content": "hi"}], role="agent"))
    with pytest.raises(TypeError):  # unrelated programming errors are not disguised
        asyncio.run(llm(TypeError("bad arg")).text("s", [], role="agent"))


def test_anthropic_kind_null_usage_keeps_the_answer(monkeypatch):
    post = lambda u, h, b: {"content": [{"type": "text", "text": "hello"}], "usage": None}
    base = Base()
    llm = ConfiguredLLM(spec(ANTH, monkeypatch), M, base, post=post, get=lambda u, h: {"data": [{"id": "c-small"}]})
    assert asyncio.run(llm.text("s", [{"role": "user", "content": "q"}], role="analyst")) == "hello"
    assert base.calls == 0 and llm.usage.input_tokens == 0


def test_header_injection_and_bad_header_names_rejected():
    import pytest

    from zerkalo.provider_config import parse_entry

    base = {"name": "p", "kind": "openai", "baseUrl": "https://x.test/v1"}
    assert parse_entry({**base, "headers": {"X-Org": "acme"}}).headers == {"X-Org": "acme"}
    for bad in ({"X-Org": "a\r\nX-Evil: 1"}, {"X-Org": "a\nb"}, {"X-Org": "a\0"}, {"Bad Name": "v"}, {"X:y": "v"}, {"": "v"}):
        with pytest.raises(ValueError, match="single-line"):
            parse_entry({**base, "headers": bad})
    # http.client encodes header values as Latin-1; anything else failed every request, silently.
    assert parse_entry({**base, "headers": {"X-Title": "Café"}}).headers == {"X-Title": "Café"}
    with pytest.raises(ValueError, match="Latin-1"):
        parse_entry({**base, "headers": {"X-Title": "Зеркало"}})


def test_api_keys_from_env_are_stripped(monkeypatch):
    from zerkalo.google_ai import api_key
    from zerkalo.llm import OpenWeightsLLM
    from zerkalo.provider_config import parse_entry

    monkeypatch.setenv("MY_KEY", "  sk-abc\n")
    assert parse_entry({"name": "p", "kind": "openai", "baseUrl": "https://x.test", "apiKeyEnv": "MY_KEY"}).key == "sk-abc"
    monkeypatch.setenv("GEMINI_API_KEY", " \n")
    monkeypatch.setenv("GOOGLE_API_KEY", "g-key\r\n")
    assert api_key() == "g-key"
    monkeypatch.setenv("ZERKALO_OPEN_WEIGHTS_KEY", "ow-key\n")
    monkeypatch.setenv("ZERKALO_OPEN_WEIGHTS_URL", " http://127.0.0.1:8080/v1/ \n")
    llm = OpenWeightsLLM(Models())
    assert llm._key == "ow-key" and llm.url == "http://127.0.0.1:8080/v1"


def test_schema_mismatch_tries_the_providers_next_model_before_the_fallback(monkeypatch):
    raw = {**OPENAI, "smart": ["sloppy", "careful"]}
    tried = []

    def post(url, headers, body):
        tried.append(body["model"])
        content = '{"wrong": 1}' if body["model"] == "sloppy" else '{"headline": "ok"}'
        return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}}

    nxt = Base()
    llm = ConfiguredLLM(spec(raw, monkeypatch), M, nxt, post=post)
    assert asyncio.run(llm.structured("s", "p", Note, role="analyst")).headline == "ok"
    assert tried == ["sloppy", "careful"] and nxt.calls == 0
    assert llm.usage.input_tokens == 10  # the unusable answer's tokens were still spent
    assert asyncio.run(llm.structured("s", "p", Note, role="analyst")).headline == "ok"
    assert tried[2:] == ["careful"]  # the sloppy model is cooled down


def test_claude_key_from_env_is_stripped(monkeypatch):
    from zerkalo.llm import ClaudeLLM

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test\r\n")
    assert ClaudeLLM(Models()).client.api_key == "sk-ant-test"


def test_claude_blank_text_answer_is_an_error():
    import asyncio
    from types import SimpleNamespace

    import pytest

    from zerkalo.config import Models
    from zerkalo.llm import ClaudeLLM, ZerkaloLLMError

    def resp(blocks, stop="end_turn"):
        return SimpleNamespace(content=blocks, stop_reason=stop,
                               usage=SimpleNamespace(input_tokens=3, output_tokens=0))

    class Beta:
        def __init__(self, r):
            self.r, self.messages = r, self

        async def create(self, **_):
            return self.r

    def llm(r):
        client = type("C", (), {})()
        client.beta = Beta(r)
        return ClaudeLLM(Models(), client=client)

    msgs = [{"role": "user", "content": "hi"}]
    thinking_only = [SimpleNamespace(type="thinking", thinking="...")]
    with pytest.raises(ZerkaloLLMError, match="empty answer"):
        asyncio.run(llm(resp(thinking_only, "max_tokens")).text("s", msgs, role="analyst"))
    ok = [SimpleNamespace(type="text", text="Because.")]
    assert asyncio.run(llm(resp(ok)).text("s", msgs, role="analyst")) == "Because."


def test_provider_with_one_tier_serves_both_roles(monkeypatch):
    sent = []

    def post(url, headers, body):
        sent.append(body["model"])
        return {"choices": [{"message": {"content": "hi"}}]}

    only_smart = {**OPENAI, "fast": []}
    llm = ConfiguredLLM(spec(only_smart, monkeypatch), M, Base(), post=post)
    assert asyncio.run(llm.text("s", [], role="agent")) == "hi" and sent == ["big"]
    only_fast = {**OPENAI, "smart": []}
    llm = ConfiguredLLM(spec(only_fast, monkeypatch), M, Base(), post=post)
    assert asyncio.run(llm.text("s", [], role="analyst")) == "hi" and sent[-1] == "small"


def test_thought_only_answer_still_counts_its_usage(monkeypatch):
    nxt = Base()
    llm = ConfiguredLLM(spec(OPENAI, monkeypatch), M, nxt, post=lambda u, h, b: {
        "choices": [{"message": {"content": "<think>hmm</think>"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 7}})
    assert asyncio.run(llm.text("s", [{"role": "user", "content": "q"}], role="agent")) == "base"
    assert nxt.calls == 1  # unusable answer: next in the chain
    assert llm.usage.calls == 1 and llm.usage.input_tokens == 5 and llm.usage.output_tokens == 7  # but it was paid for


def test_providers_file_with_bom_and_home_path(tmp_path, monkeypatch):
    """Notepad writes a UTF-8 BOM ('not valid JSON' before); a quoted '~/x.json' is not expanded by the shell."""
    (tmp_path / "p.json").write_text(json.dumps([OPENAI]), encoding="utf-8-sig")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    msgs = []
    assert [s.name for s in load_specs({"AI_PROVIDERS_FILE": "~/p.json"}, msgs.append)] == [OPENAI["name"]]
    assert msgs == []


def test_null_message_counts_usage_and_content_parts_are_joined(monkeypatch):
    """{"message": null} raised inside _call (usage of a billed call lost); list content came back as repr text."""
    nxt = Base()
    llm = ConfiguredLLM(spec(OPENAI, monkeypatch), M, nxt, post=lambda u, h, b: {
        "choices": [{"message": None}], "usage": {"prompt_tokens": 100, "completion_tokens": 50}})
    assert asyncio.run(llm.text("s", [{"role": "user", "content": "q"}], role="agent")) == "base"
    assert llm.usage.calls == 1 and llm.usage.input_tokens == 100 and llm.usage.output_tokens == 50
    parts = {"choices": [{"message": {"content": [{"type": "text", "text": "h"}, {"type": "text", "text": "i"}]}}]}
    llm = ConfiguredLLM(spec(OPENAI, monkeypatch), M, Base(), post=lambda u, h, b: parts)
    assert asyncio.run(llm.text("s", [{"role": "user", "content": "q"}], role="agent")) == "hi"


def test_api_key_env_name_is_stripped_and_matched_whole(monkeypatch):
    from zerkalo.provider_config import parse_entry

    monkeypatch.setenv("MY_KEY", "sk-abc")
    for env in ("MY_KEY\n", " MY_KEY ", "\tMY_KEY\r\n"):  # pasted from a shell or .env
        spec = parse_entry({"name": "p", "kind": "openai", "baseUrl": "https://x.test", "apiKeyEnv": env})
        assert spec.api_key_env == "MY_KEY" and spec.key == "sk-abc"
    for env in ("MY KEY", "MY_KEY\nOTHER", "1KEY"):
        with pytest.raises(ValueError, match="apiKeyEnv"):
            parse_entry({"name": "p", "kind": "openai", "baseUrl": "https://x.test", "apiKeyEnv": env})


@pytest.mark.parametrize("content", [None, ["x"], [{"type": "text", "text": None}]])
def test_anthropic_kind_odd_content_fails_over_and_still_counts_the_billed_call(monkeypatch, content):
    post = lambda u, h, b: {"content": content, "usage": {"input_tokens": 7, "output_tokens": 1}}
    base = Base()
    llm = ConfiguredLLM(spec(ANTH, monkeypatch), M, base, post=post, get=lambda u, h: {"data": []})
    assert asyncio.run(llm.text("s", [{"role": "user", "content": "q"}], role="analyst")) == "base"
    assert base.calls == 1 and llm.usage.input_tokens == 7  # the crash used to skip the usage count


def test_provider_key_no_header_can_carry_is_skipped_with_a_warning(monkeypatch, capsys):
    # A Cyrillic letter or smart quote pasted into the key: http.client failed every request
    # inside the per-model handler, so the provider silently never answered.
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-абв”")
    warned = []
    base = Base()
    assert build_chain(base, M, parse_specs(json.dumps([OPENAI])), warn=warned.append) is base
    assert len(warned) == 1 and "MISTRAL_API_KEY" in warned[0] and "абв" not in warned[0]


def test_google_key_no_header_can_carry_is_skipped_with_a_warning(monkeypatch, capsys):
    from zerkalo.google_ai import GoogleLLM
    from zerkalo.llm import make_llm

    for var in ("ZERKALO_LLM", "ZERKALO_OPEN_WEIGHTS_URL", "AI_PROVIDERS_JSON", "AI_PROVIDERS_FILE", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ZERKALO_OPEN_WEIGHTS_URL", "http://localhost:1/v1")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza—key")
    llm = make_llm(M, mock=False)
    assert not isinstance(llm, GoogleLLM)
    err = capsys.readouterr().err
    assert "Google skipped" in err and "AIza" not in err
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-key")
    assert isinstance(make_llm(M, mock=False), GoogleLLM)


def test_entry_with_no_models_is_skipped_with_a_warning():
    warned = []
    base = {"name": "nomodels", "kind": "openai", "baseUrl": "https://x.test/v1"}
    assert parse_specs(json.dumps([base, {**base, "smart": [], "fast": []}]), warned.append) == []
    assert len(warned) == 2 and all("nomodels" in w and "smart or fast" in w for w in warned)
    # one tier is enough (it serves both roles); a gemini entry takes its models from Google's list
    assert [s.name for s in parse_specs(json.dumps([{**base, "fast": ["m"]}, {"name": "g", "kind": "gemini"}]))] == ["nomodels", "g"]


def test_claude_llm_through_the_real_sdk_over_a_mock_transport():
    """ClaudeLLM against the installed anthropic SDK (no network): the request carries each role's
    model and effort, the fallback beta and the schema; the parsed answer, refusals and an empty
    answer come back as documented. Catches an SDK upgrade that renames or drops a parameter."""
    import asyncio
    import json

    import anthropic
    import pytest
    from pydantic import BaseModel
    try:  # anthropic 2.x builds on httpx2; older releases on httpx
        import httpx2 as httpx
    except ImportError:
        import httpx

    from zerkalo.config import Models
    from zerkalo.llm import FALLBACK_BETA, ClaudeLLM, ZerkaloLLMError

    class Out(BaseModel):
        x: int

    seen: list[tuple[dict, dict]] = []
    reply = {"stop_reason": "end_turn", "text": None}

    def handler(req):
        body = json.loads(req.content)
        seen.append((dict(req.headers), body))
        structured = "format" in body.get("output_config", {})
        text = reply["text"] if reply["text"] is not None else (json.dumps({"x": 3}) if structured else "hello")
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
            "content": [{"type": "text", "text": text}] if text else [],
            "stop_reason": reply["stop_reason"], "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 2}})

    client = anthropic.AsyncAnthropic(api_key="test-key", max_retries=0,
                                      http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    models = Models(agent="agent-model", analyst="analyst-model", agent_effort="low", analyst_effort="high")
    llm = ClaudeLLM(models, client=client)

    assert asyncio.run(llm.structured("s", "p", Out, role="agent")) == Out(x=3)
    assert asyncio.run(llm.text("s", [{"role": "user", "content": "hi"}], role="analyst")) == "hello"
    (h1, b1), (h2, b2) = seen
    assert b1["model"] == "agent-model" and b1["output_config"]["effort"] == "low"
    assert b1["output_config"]["format"]["schema"]["required"] == ["x"]
    assert b2["model"] == "analyst-model" and b2["output_config"] == {"effort": "high"}
    for headers, body in seen:
        assert FALLBACK_BETA in headers["anthropic-beta"] and body["fallbacks"] == "default"
    assert (llm.usage.calls, llm.usage.input_tokens, llm.usage.output_tokens) == (2, 10, 4)

    reply.update(stop_reason="refusal", text="")
    with pytest.raises(ZerkaloLLMError, match="declined"):
        asyncio.run(llm.text("s", [{"role": "user", "content": "hi"}], role="agent"))
    reply.update(stop_reason="max_tokens", text="")
    with pytest.raises(ZerkaloLLMError, match="empty answer"):
        asyncio.run(llm.text("s", [{"role": "user", "content": "hi"}], role="agent"))
    reply.update(stop_reason="end_turn", text='{"x": "not a number"}')
    with pytest.raises(ZerkaloLLMError):
        asyncio.run(llm.structured("s", "p", Out, role="agent"))


def test_configured_provider_fails_over_within_a_bounded_budget(monkeypatch):
    """Like GoogleLLM: at most MAX_MODELS_PER_CALL models and CALL_BUDGET_SECONDS of request time per call."""
    from zerkalo.google_ai import CALL_BUDGET_SECONDS, MAX_MODELS_PER_CALL

    many = {**OPENAI, "smart": [f"m{i}" for i in range(20)]}
    tried = []

    def failing(url, h, b):
        tried.append(b["model"])
        raise GoogleAPIError(503, "busy")

    base = Base()
    assert asyncio.run(ConfiguredLLM(spec(many, monkeypatch), M, base, post=failing).text("s", [], role="analyst")) == "base"
    assert len(tried) == MAX_MODELS_PER_CALL and base.calls == 1

    now, tried = [0.0], []

    def stalling(url, h, b):
        tried.append(b["model"])
        now[0] += CALL_BUDGET_SECONDS
        raise OSError("timed out")

    base = Base()
    llm = ConfiguredLLM(spec(many, monkeypatch), M, base, post=stalling, clock=lambda: now[0])
    assert asyncio.run(llm.text("s", [], role="analyst")) == "base"
    assert len(tried) == 1 and base.calls == 1


def test_configured_provider_built_in_poster_gets_the_remaining_budget_as_its_timeout(monkeypatch):
    import zerkalo.providers as prov

    now, timeouts = [0.0], []

    def fake_request(method, url, headers, body=None, timeout=prov.REQUEST_TIMEOUT):
        timeouts.append(timeout)
        now[0] += 280
        raise OSError("timed out")

    monkeypatch.setattr(prov, "_request", fake_request)
    many = {**OPENAI, "smart": ["a", "b", "c"]}
    base = Base()
    llm = ConfiguredLLM(spec(many, monkeypatch), M, base, clock=lambda: now[0])
    assert asyncio.run(llm.text("s", [], role="analyst")) == "base"
    assert timeouts == [prov.REQUEST_TIMEOUT, 30.0] and base.calls == 1


def test_auto_model_listing_uses_the_short_listing_timeout(monkeypatch):
    """The `auto` /models GET runs synchronously on the event loop; with the 300 s request timeout a
    stalled endpoint froze every concurrent agent call for minutes (again each minute while failing)."""
    import zerkalo.providers as prov
    from zerkalo.google_ai import LIST_TIMEOUT, REQUEST_TIMEOUT

    seen = []

    def fake_request(method, url, headers, body=None, timeout=REQUEST_TIMEOUT):
        seen.append((method, timeout))
        return {"data": [{"id": "claude-haiku-x"}]}

    monkeypatch.setattr(prov, "_request", fake_request)
    llm = ConfiguredLLM(spec(ANTH, monkeypatch), M, Base())
    assert llm.candidates("agent") == ["claude-haiku-x"]
    assert seen == [("GET", LIST_TIMEOUT)] and LIST_TIMEOUT <= 30


def test_claude_sdk_status_and_connection_errors_are_named_and_structured_refusal():
    """Each SDK failure class becomes a ZerkaloLLMError saying what happened (agents then fall
    back to the rule model; report/interview print it), on both the structured and text paths."""
    import asyncio
    from types import SimpleNamespace

    import anthropic
    import pytest
    try:  # anthropic 2.x builds its errors on httpx2
        import httpx2 as httpx
    except ImportError:
        import httpx
    from pydantic import BaseModel

    from zerkalo.llm import ClaudeLLM, ZerkaloLLMError

    class Out(BaseModel):
        x: int

    class Beta:
        def __init__(self, outcome):
            self.outcome, self.messages = outcome, self

        async def parse(self, **_):
            if isinstance(self.outcome, BaseException):
                raise self.outcome
            return self.outcome

        create = parse

    def llm(outcome):
        client = type("C", (), {})()
        client.beta = Beta(outcome)
        return ClaudeLLM(Models(), client=client)

    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    status = lambda cls, code: cls("boom", response=httpx.Response(code, request=req), body=None)
    cases = [
        (status(anthropic.RateLimitError, 429), "rate limited", "API error 429"),
        (status(anthropic.BadRequestError, 400), r"bad request \(claude-", "API error 400"),
        (status(anthropic.InternalServerError, 500), "API error 500", "API error 500"),
        (anthropic.APIConnectionError(request=req), "connection error", "connection error"),
    ]
    for exc, structured_msg, text_msg in cases:
        with pytest.raises(ZerkaloLLMError, match=structured_msg):
            asyncio.run(llm(exc).structured("s", "p", Out, role="agent"))
        with pytest.raises(ZerkaloLLMError, match=text_msg):
            asyncio.run(llm(exc).text("s", [{"role": "user", "content": "q"}], role="agent"))

    usage = SimpleNamespace(input_tokens=5, output_tokens=1)
    refused = SimpleNamespace(stop_reason="refusal", stop_details=SimpleNamespace(category="cyber"),
                              parsed_output=None, usage=usage)
    c = llm(refused)
    with pytest.raises(ZerkaloLLMError, match=r"declined \(cyber\)"):
        asyncio.run(c.structured("s", "p", Out, role="agent"))
    assert c.usage.calls == 1 and c.usage.input_tokens == 5  # a refused call is still billed and counted
    cut = SimpleNamespace(stop_reason="max_tokens", stop_details=None, parsed_output=None, usage=usage)
    with pytest.raises(ZerkaloLLMError, match="no structured output .*max_tokens"):
        asyncio.run(llm(cut).structured("s", "p", Out, role="agent"))


def test_provider_name_must_be_text_not_null_or_boolean():
    warns = []
    for bad in (None, True, [], {"a": 1}):
        assert parse_specs(json.dumps([{**OPENAI, "name": bad}]), warns.append) == []
    assert len(warns) == 4 and all("name is required" in w for w in warns)
    assert [s.name for s in parse_specs(json.dumps([{**OPENAI, "name": 7}]), warns.append)] == ["7"]


def test_priority_too_large_for_a_float_skips_the_entry():
    # float(10**400) raised OverflowError past parse_specs' per-entry ValueError handler: a traceback.
    warnings = []
    text = '[{"name":"x","kind":"openai","baseUrl":"https://a.b/v1","smart":["m"],"priority":1%s}]' % ("0" * 400)
    assert parse_specs(text, warnings.append) == []
    assert "priority must be a number" in warnings[0]


@pytest.mark.parametrize("status", [401, 403])
def test_rejected_key_cools_the_model_for_the_bad_key_cooldown(monkeypatch, status):
    from zerkalo.google_ai import BAD_KEY_COOLDOWN
    now, calls = [0.0], []

    def post(url, headers, body):
        calls.append(body["model"])
        raise GoogleAPIError(status, "API key not valid")

    nxt = Base()
    llm = ConfiguredLLM(spec(OPENAI, monkeypatch), M, nxt, post=post, clock=lambda: now[0])
    assert asyncio.run(llm.text("s", [], role="agent")) == "base" and calls == ["small"]
    now[0] = BAD_KEY_COOLDOWN - 1
    assert llm.candidates("agent") == []
    now[0] = BAD_KEY_COOLDOWN + 1
    assert llm.candidates("agent") == ["small"]


def test_failed_auto_listing_falls_through_and_is_retried_after_a_minute_not_every_call(monkeypatch):
    from zerkalo.providers import DEFAULT_COOLDOWN
    now, gets = [1000.0], []

    def get(url, headers):
        gets.append(url)
        if len(gets) == 1:
            raise OSError("connection refused")
        return {"data": [{"id": "claude-haiku-x"}]}

    nxt = Base()
    llm = ConfiguredLLM(spec(ANTH, monkeypatch), M, nxt, get=get, post=lambda u, h, b: pytest.fail("no model to call"),
                        clock=lambda: now[0])
    assert asyncio.run(llm.text("s", [], role="agent")) == "base" and nxt.calls == 1
    assert llm.candidates("agent") == [] and len(gets) == 1  # not re-listed on every call
    now[0] += DEFAULT_COOLDOWN + 1
    assert llm.candidates("agent") == ["claude-haiku-x"] and len(gets) == 2


def test_gemini_kind_entry_joins_the_chain_with_its_own_key(monkeypatch):
    from zerkalo.google_ai import GoogleLLM
    monkeypatch.setenv("MY_GEMINI_KEY", " g-key ")
    specs = parse_specs(json.dumps([{"name": "gem", "kind": "gemini", "apiKeyEnv": "MY_GEMINI_KEY", "priority": 5},
                                    {**OPENAI, "apiKeyEnv": "MISTRAL_API_KEY"}]))
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    base = Base()
    chain = build_chain(base, M, specs)
    assert isinstance(chain, GoogleLLM) and chain.router.key == "g-key"
    assert isinstance(chain.fallback, ConfiguredLLM) and chain.fallback.fallback is base


def test_gemini_entry_without_a_key_or_duplicating_the_built_in_google_is_skipped(monkeypatch):
    """No key at all: it sent keyless requests to Google on every call. GEMINI_API_KEY only: a second
    copy of the built-in Google backend, so every failed call was retried on Google twice."""
    from zerkalo.google_ai import GoogleLLM
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    entry = parse_specs(json.dumps([{"name": "gem", "kind": "gemini"}]))
    base, warns = Base(), []
    assert build_chain(base, M, entry, warn=warns.append) is base
    assert warns == ["provider 'gem': a gemini entry needs a key (apiKeyEnv, or GEMINI_API_KEY / GOOGLE_API_KEY); skipped"]

    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    google = lambda nxt: GoogleLLM(M, nxt)  # noqa: E731
    warns.clear()
    chain = build_chain(base, M, entry, google, warn=warns.append)
    assert isinstance(chain, GoogleLLM) and chain.fallback is base
    assert warns == ["provider 'gem': uses the same Google key as the built-in Google backend; skipped"]
    # without the built-in Google backend (or with a key of its own) the entry is the Google provider
    warns.clear()
    chain = build_chain(base, M, entry, warn=warns.append)
    assert isinstance(chain, GoogleLLM) and chain.router.key == "g-key" and chain.fallback is base and not warns
    monkeypatch.setenv("OTHER_GEMINI_KEY", "g-other")
    own = parse_specs(json.dumps([{"name": "gem2", "kind": "gemini", "apiKeyEnv": "OTHER_GEMINI_KEY"}]))
    chain = build_chain(base, M, own, google, warn=warns.append)
    assert isinstance(chain, GoogleLLM) and isinstance(chain.fallback, GoogleLLM) and not warns
