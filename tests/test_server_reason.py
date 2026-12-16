"""An open-weight server's HTTP error keeps the server's own explanation, briefly and without the key."""

import io
import urllib.error

import pytest

from zerkalo import llm as llm_module
from zerkalo.config import Models
from zerkalo.llm import OpenWeightsLLM, ZerkaloLLMError


def _failing(monkeypatch, body: bytes, key: str = "") -> str:
    def refuse(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(body))

    monkeypatch.setattr(llm_module, "urlopen", refuse)
    monkeypatch.setenv("ZERKALO_OPEN_WEIGHTS_KEY", key)
    model = OpenWeightsLLM(Models(), url="http://localhost:11434/v1")
    with pytest.raises(ZerkaloLLMError) as caught:
        import asyncio

        asyncio.run(model.text("system", [{"role": "user", "content": "hi"}], role="agent"))
    return str(caught.value)


@pytest.mark.parametrize("body", [
    b'{"error": {"message": "model \\"qwen3:8b\\" not found"}}',
    b'{"error": "model \\"qwen3:8b\\" not found"}',
    b'{"message": "model \\"qwen3:8b\\" not found"}',
])
def test_json_error_message_is_reported(monkeypatch, body):
    assert _failing(monkeypatch, body) == (
        'open-weight model server error: HTTP 404 Not Found: model "qwen3:8b" not found')


@pytest.mark.parametrize("body", [b"404 page\nnot found", b"[1, 2]", b'{"error": 5}'])
def test_other_bodies_are_shown_on_one_line(monkeypatch, body):
    said = _failing(monkeypatch, body)
    assert said.endswith(": " + " ".join(body.decode().split()))


def test_empty_body_leaves_the_status(monkeypatch):
    assert _failing(monkeypatch, b"") == "open-weight model server error: HTTP 404 Not Found"


def test_long_body_is_cut(monkeypatch):
    said = _failing(monkeypatch, b"x" * 100_000)
    assert said.endswith("…") and len(said) < 300


def test_echoed_key_is_hidden_even_across_the_cut(monkeypatch):
    key = "-".join(["sk", "abcde", "0123456789" + "uvwxyz"])  # built here: no key-shaped literal in the repo
    said = _failing(monkeypatch, ("." * 190 + f" bad token {key}").encode(), key=key)
    assert key[:8] not in said
    said = _failing(monkeypatch, f"bad token {key}".encode(), key=key)
    assert said.endswith("bad token [key]")
