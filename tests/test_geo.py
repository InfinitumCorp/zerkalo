"""Cyber geo-routing: synthetic .dat fixtures, the saved switch, and an unchanged forecast when off."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from zerkalo.cli import main
from zerkalo.config import Scenario, load_scenario
from zerkalo.geo import (
    parse_geoip,
    parse_geosite,
    GeoDB,
)
from zerkalo.geo_fetch import ChecksumMismatch, install_datasets, load_lock, parse_sha256sum, sha256_bytes
from zerkalo.llm import MockLLM
from zerkalo.settings import Settings, geo_routing_enabled, save_settings, set_cli_geo_override
from zerkalo.simulation import Simulation

ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
EXAMPLE = ROOT / "examples" / "weekend-pedestrian" / "scenario.yaml"
LOCK = ROOT / "data" / "geo.lock.json"

SCENARIO_KEYS = [
    "name", "proposition", "goal", "context", "seed_files", "segments", "premise", "variants",
    "n_agents", "n_llm_agents", "rounds", "active_fraction", "language", "random_seed", "models",
]

GEOIP_US = bytes.fromhex("0a0e0a02555312080a040a0000001008")
GEOSITE_NEWS = bytes.fromhex("0a170a046e657773120f0802120b6578616d706c652e636f6d")
GEOSITE_NEWS_ATTR = bytes.fromhex("0a1c0a046e65777312140802120b6578616d706c652e636f6d1a030a0178")


def run(coro):
    return asyncio.run(coro)


def test_hardcoded_protobuf_samples():
    ips = parse_geoip(GEOIP_US)
    assert ips.country("10.1.2.3") == "US"
    assert ips.country("11.0.0.1") is None
    sites = parse_geosite(GEOSITE_NEWS)
    assert sites.categories("www.example.com") == ["news"]
    assert sites.categories("example.com") == ["news"]
    assert sites.categories("notexample.com") == []
    assert sites.categories("example.com.evil") == []
    # an ignored attribute does not change the category
    assert parse_geosite(GEOSITE_NEWS_ATTR).categories("a.example.com") == ["news"]


def test_truncated_protobuf_is_rejected():
    with pytest.raises(ValueError, match="truncated"):
        parse_geoip(bytes.fromhex("0a05ffff"))


def test_fixture_files_cover_prefix_domain_and_regex():
    db = GeoDB.load(FIXTURES)
    assert db.country("10.1.2.9") == "CN"  # /24 beats the /8
    assert db.country("10.2.0.1") == "US"
    assert db.country("10.9.0.1") == "US"  # reverse_match entry is not a country
    assert db.country("9.9.9.9") is None
    assert db.country("2001:db8::1") == "SE"
    assert db.country("2001:db9::1") is None
    assert db.categories("www.example.com") == ["news"]
    assert db.categories("EXACT.test") == ["exact"]
    assert db.categories("www.exact.test") == []
    assert db.categories("myads.example") == ["ads"]
    assert db.categories("ads.example.com") == ["ads", "news"]
    assert db.categories("x.test") == ["rx"]
    assert db.categories("xx.test") == []
    assert db.classify("10.1.2.9")["country"] == "CN"
    assert db.classify("www.example.com")["categories"] == ["news"]
    assert db.classify("not a host") is None


def test_lockfile_pins_v2fly_release_assets():
    datasets = {item["name"]: item for item in load_lock(LOCK)}
    geoip = datasets["geoip.dat"]
    geosite = datasets["geosite.dat"]
    assert geoip["tag"] == "202611080027"
    assert geoip["sha256"] == "eedb24b3b9fcba27e06b92c0428dab90d9496083091ae4cf39e11387fd99d0e2"
    assert geoip["url"] == "https://github.com/v2fly/geoip/releases/download/202611080027/geoip.dat"
    assert geoip["sha256sum_url"].endswith("/geoip.dat.sha256sum")
    assert geoip["license"] == "CC-BY-SA-4.0"
    assert geosite["tag"] == "20261108011013"
    assert geosite["sha256"] == "dc4192dd1b644a38276ed06136d26e729fa674d25785adb38c87e040e92376b2"
    assert geosite["source_asset"] == "dlc.dat"
    assert geosite["url"] == (
        "https://github.com/v2fly/domain-list-community/releases/download/20261108011013/dlc.dat"
    )
    assert geosite["license"] == "MIT"
    assert set(datasets) == {"geoip.dat", "geosite.dat"}
    assert "data/geo/" in (ROOT / ".gitignore").read_text(encoding="utf-8")


def test_official_checksum_text_parses():
    assert parse_sha256sum(
        "eedb24b3b9fcba27e06b92c0428dab90d9496083091ae4cf39e11387fd99d0e2  geoip.dat\n"
    ) == "eedb24b3b9fcba27e06b92c0428dab90d9496083091ae4cf39e11387fd99d0e2"


def _lock(tmp_path: Path, name: str, digest: str) -> Path:
    path = tmp_path / "geo.lock.json"
    path.write_text(json.dumps({
        "datasets": [{
            "name": name,
            "tag": "test",
            "url": f"https://example.test/{name}",
            "sha256sum_url": f"https://example.test/{name}.sha256sum",
            "sha256": digest,
        }]
    }), encoding="utf-8")
    return path


class _Body:
    def __init__(self, data: bytes):
        self._data = data

    def read(self, _n=-1):
        data, self._data = self._data, b""
        return data

    def close(self):
        pass


def test_fetch_installs_when_checksums_match(tmp_path):
    payload = b"synthetic-geo"
    digest = sha256_bytes(payload)
    lock = _lock(tmp_path, "geoip.dat", digest)

    def opener(url: str):
        if url.endswith(".sha256sum"):
            return _Body(f"{digest}  geoip.dat\n".encode())
        return _Body(payload)

    installed = install_datasets(lock, tmp_path / "geo", opener)
    assert installed == [("geoip.dat", digest)]
    assert (tmp_path / "geo" / "geoip.dat").read_bytes() == payload
    assert not (tmp_path / "geo" / ".geoip.dat.partial").exists()


def test_fetch_stops_when_official_sum_differs(tmp_path):
    digest = "ab" * 32
    lock = _lock(tmp_path, "geoip.dat", "cd" * 32)
    calls = []

    def opener(url: str):
        calls.append(url)
        return _Body(f"{digest}  geoip.dat\n".encode())

    with pytest.raises(ChecksumMismatch, match="checksum mismatch") as caught:
        install_datasets(lock, tmp_path / "geo", opener)
    assert caught.value.official == digest
    assert caught.value.downloaded is None
    assert calls == ["https://example.test/geoip.dat.sha256sum"]
    assert not (tmp_path / "geo" / "geoip.dat").exists()


def test_fetch_stops_when_download_differs(tmp_path):
    digest = sha256_bytes(b"good")
    lock = _lock(tmp_path, "geosite.dat", digest)

    def opener(url: str):
        if url.endswith(".sha256sum"):
            return _Body(f"{digest}  dlc.dat\n".encode())
        return _Body(b"tampered")

    with pytest.raises(ChecksumMismatch, match="downloaded") as caught:
        install_datasets(lock, tmp_path / "geo", opener)
    assert caught.value.downloaded == sha256_bytes(b"tampered")
    assert not (tmp_path / "geo" / "geosite.dat").exists()


def test_switch_defaults_off_and_persists(monkeypatch):
    assert geo_routing_enabled() is False
    monkeypatch.setenv("INFINITUM_GEO_ENABLED", "0")
    save_settings(Settings(geo_routing=True))
    assert geo_routing_enabled() is False
    monkeypatch.setenv("INFINITUM_GEO_ENABLED", "1")
    assert geo_routing_enabled() is True
    monkeypatch.delenv("INFINITUM_GEO_ENABLED")
    assert geo_routing_enabled() is True  # saved file
    bare = Scenario(name="n", proposition="p")
    assert "geo_routing" not in bare.model_fields_set
    forced = Scenario(name="n", proposition="p", geo_routing=False)
    assert geo_routing_enabled(forced) is False
    set_cli_geo_override(True)
    assert geo_routing_enabled(forced) is True
    set_cli_geo_override(None)


def test_bad_env_value_is_rejected(monkeypatch):
    monkeypatch.setenv("INFINITUM_GEO_ENABLED", "maybe")
    with pytest.raises(Exception, match="INFINITUM_GEO_ENABLED"):
        geo_routing_enabled()


def test_settings_command_persists(capsys):
    assert main(["settings"]) == 0
    assert "cyber geo-routing: off" in capsys.readouterr().out
    assert main(["settings", "--geo-routing"]) == 0
    assert "cyber geo-routing: on" in capsys.readouterr().out
    assert geo_routing_enabled() is True
    assert main(["settings", "--no-geo-routing"]) == 0
    assert geo_routing_enabled() is False


def test_off_forecast_is_unchanged_and_on_only_annotates(tmp_path, monkeypatch):
    monkeypatch.setenv("ZERKALO_GEO_DIR", str(FIXTURES))
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds = 24, 0, 2
    sc.proposition = "Residents mention www.example.com and 10.1.2.9"
    set_cli_geo_override(False)
    off = run(Simulation(sc, MockLLM()).run())
    off_dir = off.save(tmp_path / "off")
    set_cli_geo_override(True)
    on = run(Simulation(sc, MockLLM()).run())
    on_dir = on.save(tmp_path / "on")

    assert off.timeline == on.timeline
    assert off.summary() == on.summary()
    assert [a.stance for a in off.agents] == [a.stance for a in on.agents]
    assert not (off_dir / "geo.json").exists()
    saved = json.loads((off_dir / "scenario.json").read_text(encoding="utf-8"))
    assert list(saved) == SCENARIO_KEYS
    assert "geo_routing" not in (off_dir / "summary.json").read_text(encoding="utf-8")
    annotated = json.loads((on_dir / "geo.json").read_text(encoding="utf-8"))
    assert annotated["policy"] == "cyber-geo-routing"
    by_value = {item["value"]: item for item in annotated["matches"]}
    assert by_value["10.1.2.9"]["country"] == "CN"
    assert by_value["www.example.com"]["categories"] == ["news"]
    # the saved forecast files, aside from the annotation, match
    for name in ("summary.json", "timeline.json", "posts.jsonl", "agents.json"):
        assert (off_dir / name).read_bytes() == (on_dir / name).read_bytes()


def test_missing_data_does_not_change_the_run(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("ZERKALO_GEO_DIR", str(tmp_path / "empty"))
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds = 16, 0, 1
    set_cli_geo_override(False)
    off = run(Simulation(sc, MockLLM()).run())
    set_cli_geo_override(True)
    with caplog.at_level("WARNING"):
        on = run(Simulation(sc, MockLLM()).run())
        on_dir = on.save(tmp_path / "on")
    assert off.timeline == on.timeline
    payload = json.loads((on_dir / "geo.json").read_text(encoding="utf-8"))
    assert "error" in payload
    assert "cyber geo-routing" in caplog.text


def test_cli_flag_and_saved_switch(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ZERKALO_GEO_DIR", str(FIXTURES))
    scenario = tmp_path / "scenario.yaml"
    scenario.write_text(
        "name: geo\nproposition: 'See www.example.com from 10.1.2.9'\n"
        "n_agents: 12\nn_llm_agents: 0\nrounds: 1\nrandom_seed: 1\n",
        encoding="utf-8",
    )
    out = tmp_path / "runs"
    assert main(["run", str(scenario), "--mock", "--out", str(out)]) == 0
    first = capsys.readouterr().out
    assert "cyber geo-routing" not in first
    assert list(out.rglob("geo.json")) == []

    assert main(["run", str(scenario), "--mock", "--geo-routing", "--out", str(out)]) == 0
    second = capsys.readouterr().out
    assert "cyber geo-routing: annotated" in second
    written = list(out.rglob("geo.json"))
    assert len(written) == 1
    body = json.loads(written[0].read_text(encoding="utf-8"))
    assert any(item["country"] == "CN" for item in body["matches"])

    save_settings(Settings(geo_routing=True))
    assert main(["run", str(scenario), "--mock", "--no-geo-routing", "--out", str(out)]) == 0
    third = capsys.readouterr().out
    assert "cyber geo-routing" not in third


def test_cli_rejects_bad_env(monkeypatch, tmp_path):
    monkeypatch.setenv("INFINITUM_GEO_ENABLED", "maybe")
    scenario = tmp_path / "scenario.yaml"
    scenario.write_text("name: geo\nproposition: p\n", encoding="utf-8")
    assert main(["run", str(scenario), "--mock", "--rounds", "1", "--out", str(tmp_path / "out")]) == 2


def test_init_template_mentions_the_switch(tmp_path):
    assert main(["init", str(tmp_path / "fresh")]) == 0
    text = (tmp_path / "fresh" / "scenario.yaml").read_text(encoding="utf-8")
    assert "geo_routing: false" in text
    assert load_scenario(tmp_path / "fresh" / "scenario.yaml").geo_routing is False
    assert "geo_routing" not in load_scenario(tmp_path / "fresh" / "scenario.yaml").model_fields_set


def test_domain_followed_by_prose_punctuation_is_classified():
    db = GeoDB.load(FIXTURES)
    assert db.classify("www.example.com:")["value"] == "www.example.com"
    assert db.classify("www.example.com-")["categories"] == ["news"]
    assert db.classify("::1")["kind"] == "ip"


def test_cidr_with_omitted_zero_prefix_is_default_route():
    # GeoIP{country_code="ZZ", cidr=[CIDR{ip=0.0.0.0}]} with prefix 0 omitted, as proto3 encodes it
    data = bytes.fromhex("0a0c0a025a5a12060a0400000000")
    assert parse_geoip(data).country("8.8.8.8") == "ZZ"


def test_lockfile_refuses_non_https_urls(tmp_path):
    lock = _lock(tmp_path, "geoip.dat", "ab" * 32)
    data = json.loads(lock.read_text(encoding="utf-8"))
    data["datasets"][0]["url"] = "file:///etc/passwd"
    lock.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="https"):
        load_lock(lock)


def test_saved_run_annotation_skips_undecodable_files(tmp_path, monkeypatch):
    from zerkalo.geo import annotate_saved_run
    monkeypatch.setenv("ZERKALO_GEO_DIR", str(FIXTURES))
    monkeypatch.setenv("INFINITUM_GEO_ENABLED", "1")
    (tmp_path / "posts.jsonl").write_bytes(b"\xff\xfe bad")
    (tmp_path / "summary.json").write_text('{"note": "see www.example.com"}', encoding="utf-8")
    annotate_saved_run(tmp_path)
    data = json.loads((tmp_path / "geo.json").read_text(encoding="utf-8"))
    assert [m["value"] for m in data["matches"]] == ["www.example.com"]


def test_settings_command_repairs_an_unreadable_file(capsys):
    from zerkalo.settings import settings_path

    path = settings_path()
    path.write_text("", encoding="utf-8")  # empty file: simply no settings yet
    assert main(["settings"]) == 0 and "cyber geo-routing: off" in capsys.readouterr().out
    path.write_text("{broken", encoding="utf-8")
    assert main(["settings"]) == 2  # viewing still reports the damage
    capsys.readouterr()
    assert main(["settings", "--no-geo-routing"]) == 0  # choosing a value rewrites it
    assert "replacing it" in capsys.readouterr().err
    assert json.loads(path.read_text(encoding="utf-8")) == {"geo_routing": False}
    assert not list(path.parent.glob(".*.tmp"))


def test_settings_and_geo_dir_env_paths_are_stripped(tmp_path, monkeypatch):
    from zerkalo.geo import geo_data_dir
    from zerkalo.settings import settings_path

    monkeypatch.setenv("ZERKALO_SETTINGS_PATH", f"  {tmp_path / 's.json'}\r\n")
    assert settings_path() == tmp_path / "s.json"
    monkeypatch.setenv("ZERKALO_GEO_DIR", f"{tmp_path}\n")
    assert geo_data_dir() == tmp_path


def test_fetch_installs_into_zerkalo_geo_dir_when_set(tmp_path, monkeypatch):
    """The README says to point ZERKALO_GEO_DIR at the lists; the fetch script must write there too,
    or the simulator never finds what was just downloaded."""
    from zerkalo.geo import geo_data_dir
    from zerkalo.geo_fetch import default_paths

    monkeypatch.setenv("ZERKALO_GEO_DIR", f" {tmp_path / 'lists'}\n")
    lock, dest = default_paths()
    assert dest == tmp_path / "lists" == geo_data_dir()
    assert lock.name == "geo.lock.json"
    monkeypatch.delenv("ZERKALO_GEO_DIR")
    assert default_paths()[1] == lock.parent / "geo"


def test_geo_dir_env_expands_home(tmp_path, monkeypatch):
    """A quoted '~/geo' in .env is not expanded by the shell; reader and fetch script must agree."""
    from zerkalo.geo import geo_data_dir
    from zerkalo.geo_fetch import default_paths

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("ZERKALO_GEO_DIR", "~/geo")
    assert geo_data_dir() == tmp_path / "geo" == default_paths()[1]


def test_saved_run_annotation_reads_json_strings_and_bom(tmp_path, monkeypatch):
    """Raw JSON spells a newline as backslash-n: 'nwww.example.com' matched nothing; a BOM lost line 1."""
    from zerkalo.geo import annotate_saved_run
    monkeypatch.setenv("ZERKALO_GEO_DIR", str(FIXTURES))
    monkeypatch.setenv("INFINITUM_GEO_ENABLED", "1")
    (tmp_path / "scenario.json").write_text(json.dumps({"context": "line one\nwww.example.com"}), encoding="utf-8")
    annotate_saved_run(tmp_path)
    data = json.loads((tmp_path / "geo.json").read_text(encoding="utf-8"))
    assert [m["value"] for m in data["matches"]] == ["www.example.com"]
    (tmp_path / "scenario.json").unlink()
    (tmp_path / "posts.jsonl").write_text(json.dumps({"text": "www.example.com"}) + "\n", encoding="utf-8-sig")
    annotate_saved_run(tmp_path)
    data = json.loads((tmp_path / "geo.json").read_text(encoding="utf-8"))
    assert [m["value"] for m in data["matches"]] == ["www.example.com"]


def test_announce_skips_a_damaged_geo_json(tmp_path, monkeypatch, capsys):
    from zerkalo.geo import announce
    monkeypatch.setenv("INFINITUM_GEO_ENABLED", "1")
    (tmp_path / "geo.json").write_text("[]", encoding="utf-8")
    announce(tmp_path)
    (tmp_path / "geo.json").write_bytes(b"\xff\xfe{")
    announce(tmp_path)
    (tmp_path / "geo.json").write_text('{"matches": [1]}', encoding="utf-8-sig")
    announce(tmp_path)
    assert "annotated 1 match(es)" in capsys.readouterr().out


@pytest.mark.parametrize("body", ['{"matches": 5}', '{"matches": true}', '{"matches": "abc"}', '{"matches": {"a": 1}}', "{}"])
def test_announce_skips_matches_that_are_not_a_list(tmp_path, monkeypatch, capsys, body):
    from zerkalo.geo import announce

    monkeypatch.setenv("INFINITUM_GEO_ENABLED", "1")
    (tmp_path / "geo.json").write_text(body, encoding="utf-8")
    announce(tmp_path)  # no crash and no made-up count
    assert capsys.readouterr().out == ""


def test_invalid_geosite_regex_warning_hides_control_characters(caplog):
    from zerkalo.geo import SiteIndex

    SiteIndex().add("bad\x1b[2J\nforged line", 1, "(")
    message = caplog.records[-1].getMessage()
    assert "skipping invalid geosite regex" in message
    assert "\x1b" not in message and "\n" not in message


def test_settings_file_with_bom_and_tilde_path(monkeypatch, tmp_path):
    from zerkalo.settings import load_settings, settings_path
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("ZERKALO_SETTINGS_PATH", "~/zk.json")
    assert settings_path() == tmp_path / "zk.json"
    (tmp_path / "zk.json").write_text('{"geo_routing": true}', encoding="utf-8-sig")  # PowerShell 5 Set-Content
    assert load_settings(strict=True).geo_routing is True


def test_ip_with_trailing_punctuation_or_port_punycode_tld_and_mapped_ipv4():
    from zerkalo.geo import GeoDB, IPIndex, SiteIndex, _matches

    db = GeoDB(IPIndex(), SiteIndex())
    db.ips.add(bytes([8, 8, 8, 8]), 32, "US")
    db.sites.add("cn", 2, "xn--p1ai")
    for text in ("see 8.8.8.8: blocked", "8.8.8.8-", "host 8.8.8.8:443", "::ffff:8.8.8.8"):
        found = _matches(db, [text])
        assert [(f["kind"], f["country"]) for f in found] == [("ip", "US")], text
    assert _matches(db, ["::1"])[0]["value"] == "::1"  # IPv6 colons are not stripped
    assert _matches(db, ["site.xn--p1ai"])[0]["categories"] == ["cn"]
    assert _matches(db, ["xn--"]) == []


def test_geosite_regex_keeps_its_published_text_and_matches_any_case():
    from zerkalo.geo import SiteIndex

    s = SiteIndex()
    s.add("letters", 1, r"^\D+\.com$")  # lowercased it became ^\d+ and matched digits only
    s.add("dot", 1, r"example\.")  # stripping the dot left a dangling backslash and the entry was dropped
    s.add("upper", 1, r"^Mixed\.Org$")
    assert s.categories("abc.com") == ["letters"]
    assert s.categories("123.com") == []
    assert s.categories("www.example.net") == ["dot"]
    assert s.categories("MIXED.org") == ["upper"]


def test_fetch_refuses_an_oversized_download_and_installs_nothing(tmp_path, monkeypatch):
    import zerkalo.geo_fetch as gf

    monkeypatch.setattr(gf, "MAX_BYTES", 100)  # the 75-byte checksum file still fits
    digest = sha256_bytes(b"x" * 120)
    lock = _lock(tmp_path, "geoip.dat", digest)
    closed = []

    class _Chunks(_Body):
        def __init__(self, data):
            super().__init__(data)
            self._left = [data[i:i + 40] for i in range(0, len(data), 40)]

        def read(self, _n=-1):
            return self._left.pop(0) if self._left else b""

        def close(self):
            closed.append(True)

    def opener(url: str):
        if url.endswith(".sha256sum"):
            return _Body(f"{digest}  geoip.dat\n".encode())
        return _Chunks(b"x" * 120)

    with pytest.raises(ValueError, match="exceeded 100 bytes"):
        install_datasets(lock, tmp_path / "geo", opener)
    assert closed == [True]  # the response is closed even when the read is cut short
    assert not list((tmp_path / "geo").iterdir())


@pytest.mark.parametrize("name", ["evil.dat", "../geoip.dat", "geoip.dat/"])
def test_lockfile_refuses_unexpected_dataset_names(tmp_path, name):
    with pytest.raises(ValueError, match="unexpected dataset name"):
        load_lock(_lock(tmp_path, name, "ab" * 32))


@pytest.mark.parametrize("digest", ["ab" * 31, "zz" * 32, "ab" * 32 + "00"])
def test_lockfile_refuses_a_malformed_digest(tmp_path, digest):
    with pytest.raises(ValueError, match="64 hex"):
        load_lock(_lock(tmp_path, "geoip.dat", digest))


@pytest.mark.parametrize("body", ['{"datasets": []}', "[]", '{"datasets": [{"name": "geoip.dat"}]}'])
def test_lockfile_refuses_empty_or_incomplete_files(tmp_path, body):
    path = tmp_path / "geo.lock.json"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        load_lock(path)


def test_lockfile_digest_is_lowercased(tmp_path):
    assert load_lock(_lock(tmp_path, "geoip.dat", "AB" * 32))[0]["sha256"] == "ab" * 32


def test_official_checksum_text_without_a_digest_is_refused():
    with pytest.raises(ValueError, match="no SHA-256"):
        parse_sha256sum("404: Not Found")


def test_fetch_main_reports_failures_with_exit_code_one(tmp_path, monkeypatch, capsys):
    import zerkalo.geo_fetch as gf

    lock = _lock(tmp_path, "geoip.dat", "cd" * 32)
    monkeypatch.setattr(gf, "default_paths", lambda: (lock, tmp_path / "geo"))

    def mismatch(url: str):
        return _Body(f"{'ab' * 32}  geoip.dat\n".encode())

    monkeypatch.setattr(gf, "default_opener", mismatch)
    monkeypatch.setattr(gf.install_datasets, "__defaults__", (mismatch,))
    assert gf.main() == 1
    assert "checksum mismatch for geoip.dat" in capsys.readouterr().err

    def offline(url: str):
        raise OSError("network unreachable")

    monkeypatch.setattr(gf.install_datasets, "__defaults__", (offline,))
    assert gf.main() == 1
    assert "geo fetch failed: network unreachable" in capsys.readouterr().err

    payload = b"ok"
    good = sha256_bytes(payload)
    lock.write_text(lock.read_text(encoding="utf-8").replace("cd" * 32, good), encoding="utf-8")

    def ok(url: str):
        return _Body(f"{good}  geoip.dat\n".encode() if url.endswith(".sha256sum") else payload)

    monkeypatch.setattr(gf.install_datasets, "__defaults__", (ok,))
    assert gf.main() == 0
    out = capsys.readouterr().out
    assert f"geoip.dat sha256 {good} ok" in out and "data directory:" in out


def test_install_names_a_file_in_the_way_of_the_data_folder(tmp_path):
    from zerkalo import geo_fetch
    blocker = tmp_path / "geo"
    blocker.write_text("not a folder", encoding="utf-8")
    with pytest.raises(NotADirectoryError, match="a file is in the way"):
        geo_fetch.install_datasets(tmp_path / "lock.json", blocker / "sub")


@pytest.mark.skipif(not hasattr(os, "symlink") or sys.platform == "win32", reason="needs POSIX symlinks")
def test_fetch_does_not_write_through_planted_links(tmp_path):
    payload = b"synthetic-geo"
    digest = sha256_bytes(payload)
    lock = _lock(tmp_path, "geoip.dat", digest)
    dest = tmp_path / "geo"
    dest.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"keep me")
    other = tmp_path / "other.txt"
    other.write_bytes(b"keep me too")
    os.symlink(victim, dest / ".geoip.dat.partial")  # the old fixed temp name
    os.symlink(other, dest / "geoip.dat")

    def opener(url: str):
        if url.endswith(".sha256sum"):
            return _Body(f"{digest}  geoip.dat\n".encode())
        return _Body(payload)

    assert install_datasets(lock, dest, opener) == [("geoip.dat", digest)]
    assert victim.read_bytes() == b"keep me"
    assert other.read_bytes() == b"keep me too"
    final = dest / "geoip.dat"
    assert not final.is_symlink() and final.read_bytes() == payload
    assert not [p for p in dest.iterdir() if p.name.endswith(".tmp")]


def test_fetch_names_a_folder_in_the_way_of_the_data_file(tmp_path):
    payload = b"synthetic-geo"
    digest = sha256_bytes(payload)
    lock = _lock(tmp_path, "geoip.dat", digest)
    (tmp_path / "geo" / "geoip.dat").mkdir(parents=True)

    def opener(url: str):
        if url.endswith(".sha256sum"):
            return _Body(f"{digest}  geoip.dat\n".encode())
        return _Body(payload)

    with pytest.raises(IsADirectoryError, match="folder is in the way"):
        install_datasets(lock, tmp_path / "geo", opener)


def test_saving_settings_keeps_unknown_keys():
    """A key written by a newer release (or by hand) must survive `zerkalo settings --geo-routing`."""
    from zerkalo.settings import load_settings, settings_path

    path = settings_path()
    path.write_text('{"geo_routing": false, "future_option": {"a": 1}}', encoding="utf-8")
    save_settings(Settings(geo_routing=True))
    assert json.loads(path.read_text(encoding="utf-8")) == {"geo_routing": True, "future_option": {"a": 1}}
    assert load_settings(strict=True).geo_routing is True
    path.write_text("[1, 2]", encoding="utf-8")  # not an object: replaced, as the repair path promises
    save_settings(Settings(geo_routing=False))
    assert json.loads(path.read_text(encoding="utf-8")) == {"geo_routing": False}


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks and POSIX modes")
def test_saving_settings_follows_a_symlink_and_keeps_permissions(tmp_path, monkeypatch):
    """Dotfile managers symlink settings.json; a save must write through the link, not replace it."""
    from zerkalo.settings import load_settings

    real = tmp_path / "dotfiles" / "settings.json"
    real.parent.mkdir()
    real.write_text('{"geo_routing": false}', encoding="utf-8")
    os.chmod(real, 0o600)
    link = tmp_path / "config" / "settings.json"
    link.parent.mkdir()
    link.symlink_to(real)
    monkeypatch.setenv("ZERKALO_SETTINGS_PATH", str(link))
    save_settings(Settings(geo_routing=True))
    assert link.is_symlink()
    assert json.loads(real.read_text(encoding="utf-8")) == {"geo_routing": True}
    assert (real.stat().st_mode & 0o777) == 0o600
    assert load_settings(strict=True).geo_routing is True
    assert not list(link.parent.glob(".*.tmp")) and not list(real.parent.glob(".*.tmp"))


@pytest.mark.parametrize("failure", ["tampered", "offline", "official"])
def test_fetch_installs_nothing_unless_every_dataset_passes(tmp_path, failure):
    payloads = {"geoip.dat": b"new-ip", "geosite.dat": b"new-site"}
    lock = tmp_path / "geo.lock.json"
    lock.write_text(json.dumps({"datasets": [
        {"name": name, "tag": "t", "url": f"https://example.test/{name}",
         "sha256sum_url": f"https://example.test/{name}.sha256sum", "sha256": sha256_bytes(body)}
        for name, body in payloads.items()
    ]}), encoding="utf-8")
    dest = tmp_path / "geo"
    dest.mkdir()
    for name in payloads:
        (dest / name).write_bytes(b"old " + name.encode())

    def opener(url: str):
        name = url.rsplit("/", 1)[1].removesuffix(".sha256sum")
        if url.endswith(".sha256sum"):
            bad = failure == "official" and name == "geosite.dat"
            digest = "ab" * 32 if bad else sha256_bytes(payloads[name])
            return _Body(f"{digest}  {name}\n".encode())
        if name == "geosite.dat":
            if failure == "offline":
                raise OSError("network unreachable")
            return _Body(b"tampered")
        return _Body(payloads[name])

    with pytest.raises((ChecksumMismatch, OSError)):
        install_datasets(lock, dest, opener)
    assert sorted(p.name for p in dest.iterdir()) == ["geoip.dat", "geosite.dat"]
    for name in payloads:
        assert (dest / name).read_bytes() == b"old " + name.encode()


@pytest.mark.parametrize("target", ["http://127.0.0.1:{port}/plain", "ftp://127.0.0.1/geoip.dat"])
def test_fetch_refuses_a_redirect_away_from_https(monkeypatch, target):
    import threading
    import urllib.error
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import zerkalo.geo_fetch as gf

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            if self.path == "/start":
                self.send_response(302)
                self.send_header("Location", target.format(port=self.server.server_port))
            else:
                self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    monkeypatch.setenv("no_proxy", "*")  # stay on this machine even where a proxy is configured
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(urllib.error.URLError, match="not https"):
            gf.default_opener(f"http://127.0.0.1:{server.server_port}/start")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert seen == ["/start"]


def test_fetch_follows_an_https_redirect():
    import urllib.request

    import zerkalo.geo_fetch as gf

    req = urllib.request.Request("https://example.invalid/geoip.dat")
    new = gf._HttpsRedirects().redirect_request(req, None, 302, "Found", {}, "https://cdn.example.invalid/geoip.dat")
    assert new.full_url == "https://cdn.example.invalid/geoip.dat"
