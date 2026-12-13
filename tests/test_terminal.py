"""Model-written and file-read text must not carry terminal escape sequences to the screen."""

import asyncio
import json
import re
from pathlib import Path

import pytest

from zerkalo.cli import main
from zerkalo.config import load_scenario
from zerkalo.llm import MockLLM
from zerkalo.provider_config import load_specs
from zerkalo.simulation import Simulation
from zerkalo.terminal import printable, printable_json

EXAMPLE = "examples/weekend-pedestrian/scenario.yaml"
# set-clipboard (OSC 52), erase line, carriage return, and the one-byte CSI
EVIL = "\x1b]52;c;ZXZpbA==\x07\x1b[2K\r\x9b31m"
RAW = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def test_printable_keeps_layout_and_text():
    assert printable("Анна\tИванова → 5%\r\nnext\n") == "Анна\tИванова → 5%\nnext\n"
    assert not RAW.search(printable(EVIL + "\x00\x7f"))


def test_printable_json_keeps_the_data():
    text = json.dumps({"name": "a\x7fb\x9bc"}, ensure_ascii=False)
    out = printable_json(text)
    assert not RAW.search(out)
    assert json.loads(out) == {"name": "a\x7fb\x9bc"}


@pytest.fixture
def evil_run(tmp_path):
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds = 20, 2, 2
    path = asyncio.run(Simulation(sc, MockLLM()).run()).save(tmp_path / "run")
    agents = json.loads((path / "agents.json").read_text(encoding="utf-8"))
    for a in agents:
        a["name"] = f"Eve{EVIL}"
        a["segment"] = f"seg{EVIL}"
    (path / "agents.json").write_text(json.dumps(agents), encoding="utf-8")
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    summary["segments"] = {f"{name}{EVIL}": seg for name, seg in summary["segments"].items()}
    (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return path


@pytest.mark.parametrize("args", [
    ["agents", "{run}"],
    ["agents", "{run}", "--segment", "nobody"],
    ["diff", "{run}", "{run}"],
    ["diff", "{run}", "{run}", "--json"],
    ["interview", "{run}", "--agent", "1,2", "--ask", "why?", "--mock"],
])
def test_commands_print_no_control_characters(evil_run, capsys, args):
    main([a.format(run=evil_run) for a in args])
    out, err = capsys.readouterr()
    assert out or err
    assert not RAW.search(out) and not RAW.search(err)


def test_a_model_reply_cannot_drive_the_terminal(evil_run, capsys, monkeypatch):
    async def reply(self, *args, **kwargs):
        return f"I agree{EVIL}"

    monkeypatch.setattr(MockLLM, "text", reply)
    assert main(["interview", str(evil_run), "--agent", "1", "--ask", "why?", "--mock"]) == 0
    out = capsys.readouterr().out
    assert "I agree" in out and not RAW.search(out)


def test_scenario_field_name_warning_is_filtered(tmp_path, capsys):
    scenario = tmp_path / "scenario.yaml"
    text = Path(EXAMPLE).read_text(encoding="utf-8")
    scenario.write_text(text + "\n" + json.dumps(f"x{EVIL}") + ": 1\n", encoding="utf-8")
    load_scenario(scenario)
    err = capsys.readouterr().err
    assert "unknown scenario field(s) ignored" in err
    assert not RAW.search(err)


def test_provider_config_warnings_are_filtered(capsys):
    entry = {"name": "p", "kind": "openai", "baseUrl": "https://example.invalid/v1",
             "apiKeyEnv": "P_KEY", "smart": ["m"], f"x{EVIL}": 1}
    assert load_specs({"AI_PROVIDERS_JSON": json.dumps([entry])})
    err = capsys.readouterr().err
    assert "unknown field(s) ignored" in err
    assert not RAW.search(err)
