"""The real urllib transports of the Google and configured-provider backends, against a loopback
HTTP server (no network): JSON in/out, headers sent, HTTP errors turned into GoogleAPIError with
the status, the (capped) body and a parsed Retry-After."""

from __future__ import annotations

import http.server
import json
import threading

import pytest

from zerkalo.google_ai import GoogleAPIError, _http_get, _http_post
from zerkalo.llm import MAX_ERROR_BODY_BYTES
from zerkalo.providers import _request


class Handler(http.server.BaseHTTPRequestHandler):
    def _reply(self, status: int, body: bytes, headers: dict | None = None) -> None:
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _route(self, sent: bytes) -> None:
        if self.path == "/ok":
            echo = {"method": self.command, "body": json.loads(sent) if sent else None,
                    "headers": {k.lower(): v for k, v in self.headers.items()}}
            self._reply(200, json.dumps(echo).encode())
        elif self.path == "/limited":
            self._reply(429, b'{"error": "slow down"}', {"Retry-After": "7"})
        elif self.path == "/date":  # an HTTP-date Retry-After is not a number of seconds
            self._reply(503, b"busy", {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})
        elif self.path == "/huge":
            self._reply(500, b"x" * (MAX_ERROR_BODY_BYTES + 5000))
        else:
            self._reply(404, b"nope")

    def do_GET(self):
        self._route(b"")

    def do_POST(self):
        self._route(self.rfile.read(int(self.headers.get("content-length") or 0)))

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def base():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def test_provider_request_posts_json_with_headers(base):
    out = _request("POST", f"{base}/ok", {"authorization": "Bearer k"}, {"model": "m", "messages": []}, timeout=10)
    assert out["method"] == "POST" and out["body"] == {"model": "m", "messages": []}
    assert out["headers"]["authorization"] == "Bearer k" and out["headers"]["content-type"] == "application/json"
    got = _request("GET", f"{base}/ok", {"x-api-key": "k"}, timeout=10)
    assert got["method"] == "GET" and got["body"] is None and got["headers"]["x-api-key"] == "k"


def test_google_transport_posts_and_gets_json(base):
    out = _http_post(f"{base}/ok", {"authorization": "Bearer g"}, {"model": "gemini-x"}, timeout=10)
    assert out["body"] == {"model": "gemini-x"} and out["headers"]["authorization"] == "Bearer g"
    assert _http_get(f"{base}/ok", {"x-goog-api-key": "g"})["headers"]["x-goog-api-key"] == "g"


@pytest.mark.parametrize("send", [
    lambda url: _request("POST", url, {}, {"q": 1}, timeout=10),
    lambda url: _http_post(url, {}, {"q": 1}, timeout=10),
])
def test_http_errors_become_google_api_errors(base, send):
    with pytest.raises(GoogleAPIError) as e:
        send(f"{base}/limited")
    assert e.value.status == 429 and e.value.retry_after == 7.0 and "slow down" in e.value.body
    with pytest.raises(GoogleAPIError) as e:
        send(f"{base}/date")
    assert e.value.status == 503 and e.value.retry_after is None and e.value.body == "busy"
    with pytest.raises(GoogleAPIError) as e:  # an error page is read only up to the cap
        send(f"{base}/huge")
    assert e.value.status == 500 and len(e.value.body) == MAX_ERROR_BODY_BYTES
    with pytest.raises(GoogleAPIError) as e:
        send(f"{base}/missing")
    assert e.value.status == 404 and e.value.body == "nope"
