"""Config validation: degenerate numeric settings fail at load, not mid-run."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from zerkalo.config import Models, Premise, Scenario


def test_models_concurrency_must_be_positive():
    assert Models(concurrency=1).concurrency == 1
    with pytest.raises(ValidationError):
        Models(concurrency=0)  # would build an asyncio.Semaphore(0) that hangs every run
    with pytest.raises(ValidationError):
        Models(concurrency=-3)


def test_scenario_population_and_round_bounds():
    ok = Scenario(name="t", proposition="p", n_agents=1, n_llm_agents=0, rounds=1, active_fraction=0.0)
    assert ok.n_agents == 1 and ok.rounds == 1
    for field, bad in [
        ("n_agents", 0),      # crashed build_graph/snapshot with max()/ZeroDivision
        ("n_llm_agents", -1),
        ("rounds", 0),
        ("rounds", -5),
        ("active_fraction", 1.5),   # outside [0, 1]
        ("active_fraction", -0.1),
    ]:
        with pytest.raises(ValidationError):
            Scenario(name="t", proposition="p", **{field: bad})


def test_premise_inject_round_must_be_a_real_round():
    assert Premise(text="x", inject_round=1).inject_round == 1
    with pytest.raises(ValidationError):
        Premise(text="x", inject_round=0)  # rounds start at 1; 0 silently never fired


def test_non_finite_numbers_and_non_utf8_scenarios_are_clean_errors(tmp_path):
    import pytest

    from zerkalo.config import ScenarioError, load_scenario

    for bad in ("premise: {text: t, stance: .nan}", "premise: {text: t, reach: .nan}",
                "segments: [{name: a, share: .nan}]", "premise: {text: t, stance: .inf}"):
        f = tmp_path / "s.yaml"
        f.write_text(f"name: x\nproposition: p\n{bad}\n", encoding="utf-8")
        with pytest.raises(ScenarioError, match="finite"):
            load_scenario(f)
    f = tmp_path / "b.yaml"
    f.write_bytes(bytes([0xFF, 0xFE, 0x00]))
    with pytest.raises(ScenarioError, match="UTF-8"):
        load_scenario(f)


def test_unknown_scenario_fields_warn_instead_of_vanishing(tmp_path, capsys):
    from zerkalo.config import load_scenario

    f = tmp_path / "s.yaml"
    f.write_text("name: x\nproposition: p\nround: 3\nrounds: 2\npremise: {text: t, reech: 0.5}\n"
                 "models: {agnet: m}\nvariants: [{text: v, lable: B}]\nsegments: [{name: a, share: 1, size: 3}]\n",
                 encoding="utf-8")
    sc = load_scenario(f)
    err = capsys.readouterr().err
    assert sc.rounds == 2
    for where, key in (("scenario", "round"), ("premise", "reech"), ("models", "agnet"),
                       ("variants[0]", "lable"), ("segments[0]", "size")):
        assert f"unknown {where} field(s) ignored: {key}" in err
    from pathlib import Path

    from zerkalo.cli import main
    load_scenario(Path(__file__).resolve().parents[1] / "examples" / "weekend-pedestrian" / "scenario.yaml")
    assert main(["init", str(tmp_path / "fresh")]) == 0
    load_scenario(tmp_path / "fresh" / "scenario.yaml")
    assert "warning" not in capsys.readouterr().err  # shipped example and init template are clean


def test_oversized_seed_material_is_rejected_before_reading(tmp_path):
    import pytest

    from zerkalo.config import MAX_SEED_BYTES, Scenario, ScenarioError

    (tmp_path / "a.md").write_text("x" * (MAX_SEED_BYTES // 2), encoding="utf-8")
    (tmp_path / "b.md").write_text("y" * (MAX_SEED_BYTES // 2 + 10), encoding="utf-8")
    ok = Scenario(name="t", proposition="p", seed_files=["a.md"], base_dir=tmp_path)
    assert len(ok.seed_text()) > MAX_SEED_BYTES // 2
    big = Scenario(name="t", proposition="p", seed_files=["a.md", "b.md"], base_dir=tmp_path)
    with pytest.raises(ScenarioError, match="too large.*b.md"):
        big.seed_text()


def test_blank_model_ids_are_rejected_and_ids_trimmed():
    import pytest
    from pydantic import ValidationError

    from zerkalo.config import Models

    assert Models(agent=" claude-x ").agent == "claude-x"
    for bad in ("", "   "):
        with pytest.raises(ValidationError, match="blank"):
            Models(analyst=bad)


def test_invalid_scenario_fields_read_as_one_line_each(tmp_path):
    import pytest

    from zerkalo.config import ScenarioError, load_scenario

    f = tmp_path / "s.yaml"
    f.write_text('proposition: p\nrounds: 0\nmodels:\n  agent: ""\n', encoding="utf-8")
    with pytest.raises(ScenarioError) as ei:
        load_scenario(f)
    msg = str(ei.value)
    assert "  name: Field required" in msg and "  rounds: " in msg and "  models.agent: model id must not be blank" in msg
    assert "errors.pydantic.dev" not in msg and "ctx" not in msg


def test_blank_proposition_or_premise_text_rejected():
    import pytest
    from pydantic import ValidationError

    from zerkalo.config import Premise, Scenario

    with pytest.raises(ValidationError, match="blank"):
        Scenario(name="t", proposition="  \n")
    with pytest.raises(ValidationError, match="blank"):
        Premise(text="")
    with pytest.raises(ValidationError, match="blank"):
        Scenario(name="t", proposition="p", variants=[{"label": "B", "text": " "}])


def test_negative_segment_share_rejected():
    ok = Scenario(name="t", proposition="p", segments=[{"name": "A", "share": 0}, {"name": "B", "share": 2}])
    assert [s.share for s in ok.segments] == [0, 2]
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        Scenario(name="t", proposition="p", segments=[{"name": "A", "share": -0.3}])


def test_empty_scenario_file_and_folder_path_have_clear_errors(tmp_path):
    from zerkalo.config import ScenarioError, load_scenario

    (tmp_path / "empty.yaml").write_text("", encoding="utf-8")
    with pytest.raises(ScenarioError, match="scenario file is empty"):
        load_scenario(tmp_path / "empty.yaml")
    (tmp_path / "dir.yaml").mkdir()
    with pytest.raises(ScenarioError, match="is a folder"):
        load_scenario(tmp_path / "dir.yaml")


def test_scenario_upper_bounds_catch_typos(tmp_path, capsys):
    """rounds: 100000 (for 10) would mean millions of paid model calls; refuse it at load and on the CLI."""
    from zerkalo.cli import main
    from zerkalo.config import MAX_AGENTS, MAX_LLM_AGENTS, MAX_ROUNDS

    ok = Scenario(name="t", proposition="p", n_agents=MAX_AGENTS, n_llm_agents=MAX_LLM_AGENTS, rounds=MAX_ROUNDS)
    assert ok.rounds == MAX_ROUNDS
    for field, value in (("rounds", MAX_ROUNDS + 1), ("n_agents", MAX_AGENTS + 1), ("n_llm_agents", MAX_LLM_AGENTS + 1)):
        with pytest.raises(ValidationError):
            Scenario(name="t", proposition="p", **{field: value})
    f = tmp_path / "s.yaml"
    f.write_text("name: x\nproposition: p\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        main(["run", str(f), "--mock", "--rounds", str(MAX_ROUNDS + 1), "--out", str(tmp_path / "o")])
    assert e.value.code == 2
    assert f"at most {MAX_ROUNDS} rounds" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_non_text_field_name_is_a_scenario_error(tmp_path):
    from zerkalo.config import ScenarioError, load_scenario

    f = tmp_path / "s.yaml"
    f.write_text("1: x\nname: a\nproposition: p\n", encoding="utf-8")
    with pytest.raises(ScenarioError, match="field names must be text"):
        load_scenario(f)


def test_lone_surrogates_in_model_output_are_replaced():
    import json

    from zerkalo.schemas import AgentAction, PersonaBatch

    a = AgentAction.model_validate(json.loads(
        '{"action":"post","target_post_id":null,"text":"hi \ud83d","new_stance":0.1,"reasoning":"\udc00"}'))
    assert a.text == "hi �" and a.reasoning == "�"
    a.text.encode("utf-8")
    b = PersonaBatch.model_validate(json.loads(
        '{"personas":[{"name":"A\ud800","age":3,"occupation":"o","city":"c","bio":"b","values":["v\udfff"],'
        '"media_diet":[],"stance":0,"certainty":0,"voice":"v"}]}'))
    assert b.personas[0].name == "A�" and b.personas[0].values == ["v�"]
    # a real (paired) emoji is untouched
    assert AgentAction(action="like", target_post_id=None, text="\U0001F600", new_stance=0, reasoning="").text == "\U0001F600"


def test_seed_file_bom_is_not_sent_to_the_model(tmp_path):
    (tmp_path / "a.md").write_text("Facts", encoding="utf-8-sig")
    sc = Scenario(name="t", proposition="p", seed_files=["a.md"], base_dir=tmp_path)
    assert "\ufeff" not in sc.seed_text() and sc.seed_text().endswith("\nFacts")


def test_scenario_yaml_lone_surrogate_is_replaced(tmp_path):
    """A YAML "\\ud83d" escape crashed the first prompt, or in a premise label the save after paid rounds."""
    from zerkalo.config import load_scenario

    f = tmp_path / "s.yaml"
    f.write_text('name: "n\\ud83d"\nproposition: "p\\ud83d"\npremise:\n  label: "A\\ud83d"\n  text: "t"\n',
                 encoding="utf-8")
    sc = load_scenario(f)
    assert sc.name == "n\ufffd" and sc.proposition == "p\ufffd"
    sc.model_dump_json()  # encodable


def test_windows_console_device_names_are_not_premise_labels(tmp_path):
    import pytest as _pytest
    from zerkalo.compare import variant_dir

    for bad in ("CONIN$", "conout$.txt", "COM\u00b9", "lpt\u00b3", "nul .x"):
        with _pytest.raises(ValueError):
            variant_dir(tmp_path, bad)
    assert variant_dir(tmp_path, "console").name == "console"


@pytest.mark.parametrize(
    "model,field",
    [
        (Scenario, "n_agents"),
        (Scenario, "n_llm_agents"),
        (Scenario, "rounds"),
        (Scenario, "active_fraction"),
        (Scenario, "random_seed"),
        (Models, "concurrency"),
        (Premise, "stance"),
        (Premise, "reach"),
        (Premise, "inject_round"),
    ],
)
def test_yaml_booleans_are_not_numbers(model, field):
    base = {"Scenario": {"name": "t", "proposition": "p"}, "Models": {}, "Premise": {"text": "x"}}[model.__name__]
    with pytest.raises(ValidationError, match="not true/false"):
        model(**base, **{field: True})


def test_yaml_boolean_count_is_a_scenario_error(tmp_path):
    from zerkalo.config import ScenarioError, load_scenario

    f = tmp_path / "s.yaml"
    f.write_text("name: x\nproposition: p\nn_agents: yes\nsegments:\n  - {name: a, share: on}\n", encoding="utf-8")
    with pytest.raises(ScenarioError) as e:
        load_scenario(f)
    assert "n_agents" in str(e.value) and "share" in str(e.value)
    f.write_text("name: x\nproposition: p\nn_agents: '50'\nrounds: 3\n", encoding="utf-8")
    s = load_scenario(f)
    assert (s.n_agents, s.rounds) == (50, 3)


def test_yaml_alias_bomb_and_self_reference_load_quickly(tmp_path, capsys):
    import time
    from zerkalo.config import ScenarioError, load_scenario
    from zerkalo.schemas import scrub
    # Nine levels of ten aliases each = a billion strings if every alias is walked as a copy.
    levels = ['a0: &a0 ["x\\ud83d","x","x","x","x","x","x","x","x","x"]']
    levels += [f"a{i}: &a{i} [{','.join([f'*a{i - 1}'] * 10)}]" for i in range(1, 9)]
    bomb = tmp_path / "bomb.yaml"
    bomb.write_text("name: bomb\nproposition: test\n" + "\n".join(levels) + "\n", encoding="utf-8")
    t = time.monotonic()
    assert load_scenario(bomb).proposition == "test"  # unknown fields only warn
    assert time.monotonic() - t < 10
    loop = tmp_path / "loop.yaml"
    loop.write_text("name: loop\nproposition: test\nx: &x [*x]\n", encoding="utf-8")
    assert load_scenario(loop).name == "loop"  # was a RecursionError traceback
    # The same alias bomb in a real field is a clear scenario error, not a hang.
    seg = tmp_path / "seg.yaml"
    seg.write_text("name: s\nproposition: test\n" + "\n".join(levels) + "\nsegments: *a8\n", encoding="utf-8")
    with pytest.raises(ScenarioError):
        load_scenario(seg)
    capsys.readouterr()
    # Sharing and cycles are kept; surrogates are still replaced in every copy.
    shared = ["\ud83d"]
    out = scrub({"a": shared, "b": shared})
    assert out["a"] == ["�"] and out["a"] is out["b"]
    cyc: list = []
    cyc.append(cyc)
    c = scrub(cyc)
    assert c[0] is c
