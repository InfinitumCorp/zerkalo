import asyncio
import json
from pathlib import Path

import pytest

from zerkalo.cli import main
from zerkalo.compare import compare, rank
from zerkalo.config import Premise, load_scenario
from zerkalo.llm import MockLLM, ZerkaloLLMError
from zerkalo.personas import _allocate
from zerkalo.report import generate
from zerkalo.simulation import Simulation

EXAMPLE = Path(__file__).parents[1] / "examples" / "weekend-pedestrian" / "scenario.yaml"


def small():
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds = 120, 12, 8
    return sc


def run(coro):
    return asyncio.run(coro)


def test_allocate_sums_exactly():
    assert sum(_allocate(97, [0.32, 0.22, 0.2, 0.16, 0.1])) == 97
    assert _allocate(10, [0.5, 0.5]) == [5, 5]


def test_population_and_graph():
    sc = small()
    sim = Simulation(sc, MockLLM())
    run(sim.setup())
    assert len(sim.agents) == 120
    assert sum(a.is_llm for a in sim.agents) == 12
    assert {a.segment for a in sim.agents} == {s.name for s in sc.segments}
    assert all(-1 <= a.stance <= 1 for a in sim.agents)
    g = sim.graph
    assert g.number_of_edges() > 120
    assert not any(u == v for u, v in g.edges)
    assert max(a.influence for a in sim.agents) == 1.0


def test_run_is_deterministic():
    a = run(Simulation(small(), MockLLM()).run())
    b = run(Simulation(small(), MockLLM()).run())
    assert a.timeline == b.timeline
    assert len(a.timeline) == 9


def test_premise_beats_baseline_and_is_seen():
    sc = small()
    base = Simulation(sc, MockLLM())
    run(base.setup())
    with_premise = run(base.fork(sc.premise).run()).summary()
    without = run(base.fork(None).run()).summary()
    assert with_premise["exposure"] > 0.1
    assert without["exposure"] == 0
    assert with_premise["final_support"] > without["final_support"]


def test_opposing_premise_lowers_support():
    sc = small()
    base = Simulation(sc, MockLLM())
    run(base.setup())
    pro = run(base.fork(sc.premise).run()).summary()
    anti = run(base.fork(Premise(label="X", text="It will be chaos for everyone.", stance=-0.9)).run()).summary()
    assert anti["final_support"] < pro["final_support"]


def test_save_report_and_compare(tmp_path):
    sc = small()
    res = run(Simulation(sc, MockLLM()).run())
    out = res.save(tmp_path / "r1")
    fc = run(generate(out, MockLLM()))
    assert fc.headline
    for f in ("summary.json", "agents.json", "timeline.json", "posts.jsonl", "report.md", "report.html"):
        assert (out / f).exists(), f
    assert "<svg" in (out / "report.html").read_text(encoding="utf-8")
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["agents"] == 120

    results = run(compare(sc, MockLLM(), tmp_path / "cmp"))
    assert len(results) == 4  # baseline + A, B, C
    ranked = rank(sc, results)
    s = [r.summary()["final_support"] for r in ranked]
    assert s == sorted(s, reverse=True)
    assert (tmp_path / "cmp" / "comparison.md").exists()


def test_cli_end_to_end(tmp_path, capsys):
    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "4", "--out", str(tmp_path)]) == 0
    run_path = next(tmp_path.iterdir())
    assert (run_path / "report.html").exists()
    assert main(["interview", str(run_path), "--agent", "0", "--ask", "Why do you feel that way?", "--mock"]) == 0
    assert "mock" in capsys.readouterr().out
    assert main(["init", str(tmp_path / "new")]) == 0
    assert load_scenario(tmp_path / "new" / "scenario.yaml").premise is not None


def test_cli_clean_errors_for_bad_scenario_files(tmp_path, capsys):
    """run on a missing, empty, or schema-incomplete scenario returns rc 2 with a
    clear message instead of an unhandled traceback (TypeError / YAMLError /
    ValidationError / FileNotFoundError were all leaking out of load_scenario)."""
    from zerkalo.config import ScenarioError

    missing = tmp_path / "nope.yaml"
    assert main(["run", str(missing), "--mock"]) == 2
    assert "scenario error" in capsys.readouterr().err.lower() and "traceback" not in capsys.readouterr().err.lower()

    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert main(["run", str(empty), "--mock"]) == 2
    assert "scenario file is empty" in capsys.readouterr().err

    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [\n", encoding="utf-8")
    assert main(["run", str(bad), "--mock"]) == 2
    assert "invalid yaml" in capsys.readouterr().err.lower()

    incomplete = tmp_path / "incomplete.yaml"
    incomplete.write_text("name: x\ncontext: hi\n", encoding="utf-8")  # missing proposition
    assert main(["run", str(incomplete), "--mock"]) == 2
    assert "missing" in capsys.readouterr().err.lower()

    # and load_scenario raises a ScenarioError, not a raw traceback type
    with pytest.raises(ScenarioError):
        load_scenario(incomplete)


def test_cli_rejects_non_positive_rounds(tmp_path):
    with pytest.raises(SystemExit) as ei:  # argparse usage error, exit code 2
        main(["run", str(EXAMPLE), "--mock", "--rounds", "0", "--out", str(tmp_path)])
    assert ei.value.code == 2
    with pytest.raises(SystemExit):
        main(["run", str(EXAMPLE), "--mock", "--rounds", "-3"])


def test_cli_clean_errors_for_missing_run_and_agent(tmp_path, capsys):
    miss = tmp_path / "does-not-exist"
    assert main(["interview", str(miss), "--agent", "0", "--ask", "hi", "--mock"]) == 2
    assert "not found" in capsys.readouterr().err.lower()
    assert main(["report", str(miss), "--mock"]) == 2
    err = capsys.readouterr().err.lower()
    assert "not found" in err and "traceback" not in err

    res = run(Simulation(small(), MockLLM()).run())
    out = res.save(tmp_path / "r1")
    assert main(["interview", str(out), "--agent", "9999", "--ask", "hi", "--mock"]) == 2
    err = capsys.readouterr().err.lower()
    assert "no agent" in err and "agent ids run 0–" in err


def test_interview_piped_stdin_quits_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a: (_ for _ in ()).throw(EOFError))
    res = run(Simulation(small(), MockLLM()).run())
    out = res.save(tmp_path / "r1")
    assert main(["interview", str(out), "--agent", "0", "--mock"]) == 0  # EOF ends the loop, no traceback


def test_seed_file_cannot_escape(tmp_path):
    scenario = tmp_path / "scenario"
    scenario.mkdir()
    (tmp_path / "secret.txt").write_text("nope", encoding="utf-8")
    (scenario / "ok.txt").write_text("visible", encoding="utf-8")
    (scenario / "scenario.yaml").write_text("name: x\nproposition: y\nseed_files:\n  - ../secret.txt\n", encoding="utf-8")
    sc = load_scenario(scenario / "scenario.yaml")
    with pytest.raises(ValueError, match="escapes"):
        sc.seed_text()
    sc.seed_files = ["ok.txt"]
    assert "visible" in sc.seed_text()


def test_compare_label_cannot_escape(tmp_path):
    sc = small()
    sc.n_agents, sc.rounds = 20, 1
    sc.variants = []
    sc.premise = Premise(label="../escape", text="hello", stance=0.2)
    with pytest.raises(ValueError, match="folder name"):
        run(compare(sc, MockLLM(), tmp_path / "cmp", include_baseline=False))
    assert not (tmp_path / "escape").exists()


def test_compare_rejects_duplicate_labels(tmp_path):
    """Two premises sharing a label would save into the same folder: the first variant's
    whole run would be silently clobbered. Refuse up front."""
    sc = small()
    sc.n_agents, sc.rounds = 12, 1
    sc.premise = Premise(label="A", text="one", stance=0.2)
    sc.variants = [Premise(label="A", text="two", stance=-0.2)]
    with pytest.raises(ValueError, match="unique"):
        run(compare(sc, MockLLM(), tmp_path / "cmp"))
    assert list((tmp_path / "cmp").rglob("summary.json")) == []


def test_missing_seed_file_is_a_clean_scenario_error(tmp_path, capsys):
    from zerkalo.config import ScenarioError
    (tmp_path / "scenario.yaml").write_text("name: x\nproposition: y\nseed_files:\n  - missing.md\n", encoding="utf-8")
    (tmp_path / "bin.md").write_bytes(b"\xff\xfe\x00bad")
    sc = load_scenario(tmp_path / "scenario.yaml")
    with pytest.raises(ScenarioError, match="not readable"):
        sc.seed_text()
    sc.seed_files = ["bin.md"]
    with pytest.raises(ScenarioError, match="UTF-8"):
        sc.seed_text()
    rc = main(["run", str(tmp_path / "scenario.yaml"), "--mock", "--out", str(tmp_path / "runs")])
    assert rc == 2
    assert "seed file not readable" in capsys.readouterr().err


def test_seed_file_that_is_a_folder_or_blank_is_named_plainly(tmp_path):
    from zerkalo.config import ScenarioError
    (tmp_path / "notes").mkdir()
    (tmp_path / "scenario.yaml").write_text("name: x\nproposition: y\nseed_files:\n  - notes\n", encoding="utf-8")
    sc = load_scenario(tmp_path / "scenario.yaml")
    with pytest.raises(ScenarioError, match="is a folder, not a file: notes"):
        sc.seed_text()
    sc.seed_files = ["  "]
    with pytest.raises(ScenarioError, match="empty entry"):
        sc.seed_text()


def test_seed_file_name_with_nul_is_a_scenario_error(tmp_path, capsys):
    # YAML "a\0b" is a legal string; os.stat raised a bare ValueError that escaped as a traceback.
    (tmp_path / "scenario.yaml").write_text('name: x\nproposition: y\nseed_files: ["a\\0b"]\n', encoding="utf-8")
    rc = main(["run", str(tmp_path / "scenario.yaml"), "--mock", "--out", str(tmp_path / "out")])
    assert rc == 2
    assert "NUL character" in capsys.readouterr().err


def test_cli_clean_errors_for_damaged_run_files(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    (run / "summary.json").write_text("{", encoding="utf-8")
    assert main(["report", str(run), "--mock"]) == 2
    assert "run data error" in capsys.readouterr().err
    (run / "summary.json").write_text("{}", encoding="utf-8")
    assert main(["report", str(run), "--mock"]) == 2
    assert "missing: scenario" in capsys.readouterr().err
    (run / "agents.json").write_text("x", encoding="utf-8")
    assert main(["interview", str(run), "--agent", "1", "--ask", "hi", "--mock"]) == 2
    assert "not valid JSON" in capsys.readouterr().err
    (run / "agents.json").write_text('[{"id": 1}]', encoding="utf-8")
    assert main(["interview", str(run), "--agent", "1", "--ask", "hi", "--mock"]) == 2
    assert "missing: name" in capsys.readouterr().err


def test_huge_integers_in_run_files_are_bad_data_not_a_crash(tmp_path, capsys):
    # A 400-digit int made math.isfinite raise OverflowError; one over 4300 digits made json raise a
    # bare ValueError (not JSONDecodeError). Both escaped report/interview as tracebacks (exit 1).
    from zerkalo.rundata import RunDataError, _is_number, read_json

    assert not _is_number(10 ** 400) and _is_number(10 ** 300) and not _is_number(True)
    f = tmp_path / "x.json"
    f.write_text('{"a": ' + "9" * 5000 + "}", encoding="utf-8")
    with pytest.raises(RunDataError, match="not valid JSON"):
        read_json(f, dict)

    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "2", "--out", str(tmp_path / "runs")]) == 0
    run_path = next((tmp_path / "runs").iterdir())
    capsys.readouterr()
    summary = (run_path / "summary.json").read_text(encoding="utf-8")
    (run_path / "summary.json").write_text(summary.replace('"rounds": 2', '"rounds": 1' + "0" * 400), encoding="utf-8")
    assert main(["report", str(run_path), "--mock"]) == 2
    assert "rounds must be a number" in capsys.readouterr().err
    (run_path / "summary.json").write_text('{"a": ' + "9" * 5000 + "}", encoding="utf-8")
    assert main(["report", str(run_path), "--mock"]) == 2
    assert "not valid JSON" in capsys.readouterr().err
    agents = json.loads((run_path / "agents.json").read_text(encoding="utf-8"))
    agents[1]["stance"] = 10 ** 400
    (run_path / "agents.json").write_text(json.dumps(agents), encoding="utf-8")
    assert main(["interview", str(run_path), "--agent", "1", "--ask", "hi", "--mock"]) == 2
    assert "run data error" in capsys.readouterr().err


def test_compare_rejects_premise_labelled_baseline(tmp_path):
    sc = small()
    sc.n_agents, sc.rounds = 12, 1
    sc.premise = Premise(label="baseline", text="one", stance=0.2)
    with pytest.raises(ValueError, match="reserved"):
        run(compare(sc, MockLLM(), tmp_path / "cmp"))
    assert list((tmp_path / "cmp").rglob("summary.json")) == []


def test_cli_compare_bad_labels_are_clean_errors(tmp_path, capsys):
    for label in ("baseline", "../up"):
        (tmp_path / "s.yaml").write_text(
            f"name: x\nproposition: y\nn_agents: 12\nrounds: 1\npremise:\n  label: '{label}'\n  text: t\n",
            encoding="utf-8")
        assert main(["compare", str(tmp_path / "s.yaml"), "--mock", "--out", str(tmp_path / "o")]) == 2
        assert "scenario error" in capsys.readouterr().err
        assert not (tmp_path / "o").exists()


def test_nan_from_model_never_becomes_full_support():
    from zerkalo.schemas import AgentAction, Segment, WorldModel, clamp
    from zerkalo.world import normalise

    nan = float("nan")
    assert clamp(nan) == 0.0 and clamp(nan, 0, 1) == 0.5 and clamp(float("inf")) == 1.0
    sim = Simulation(small(), MockLLM())
    run(sim.setup())
    a = sim.agents[0]
    before = a.stance
    sim._apply(a, AgentAction(action="ignore", target_post_id=None, text=None, new_stance=nan, reasoning=""), [], 1, {})
    assert a.stance == before
    seg = lambda share: Segment(name="s", share=share, description="", baseline_stance=nan, susceptibility=nan)
    w = normalise(WorldModel(summary="", key_facts=[], stakeholders=[], fault_lines=[], segments=[seg(nan), seg(0.5)]))
    assert [s.share for s in w.segments] == [0.0, 1.0]
    assert w.segments[0].baseline_stance == 0.0 and w.segments[0].susceptibility == 0.5
    w = normalise(WorldModel(summary="", key_facts=[], stakeholders=[], fault_lines=[], segments=[seg(0), seg(-1)]))
    assert [s.share for s in w.segments] == [0.5, 0.5]


def test_init_scenarios_always_load_and_file_errors_are_clean(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["init", "."]) == 0
    assert load_scenario(tmp_path / "scenario.yaml").name == tmp_path.name
    for name in ("yes", "2026"):
        assert main(["init", name]) == 0
        assert load_scenario(tmp_path / name / "scenario.yaml").name == name
    (tmp_path / "afile").write_text("x", encoding="utf-8")
    capsys.readouterr()
    assert main(["init", "afile/sub"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("file error") and "Traceback" not in err


def test_init_keeps_existing_seed_material(tmp_path):
    brief = tmp_path / "camp" / "seed" / "brief.md"
    brief.parent.mkdir(parents=True)
    brief.write_text("my research notes", encoding="utf-8")
    assert main(["init", str(tmp_path / "camp")]) == 0
    assert brief.read_text(encoding="utf-8") == "my research notes"
    assert (tmp_path / "camp" / "scenario.yaml").exists()


def test_compare_labels_must_be_portable_and_unique_ignoring_case(tmp_path):
    from zerkalo.compare import check_labels

    for labels in (["A", "a"], ["Baseline"], ["A.", "B"], ["CON"], ["nul.txt"], ["a?b"], ["a b "], ["x" * 65],
                   ["café", "café"], ["Été", "été"]):  # one folder on macOS
        sc = small()
        sc.premise = None
        sc.variants = [Premise(label=lab, text=f"text {i}") for i, lab in enumerate(labels)]
        with pytest.raises(ValueError):
            check_labels(sc, tmp_path)
    sc = small()
    sc.premise = None
    sc.variants = [Premise(label=lab, text=f"text {i}") for i, lab in enumerate(["A", "short-v2", "Вариант 1", "y" * 64])]
    check_labels(sc, tmp_path)


def test_interview_blank_name_and_bad_stance_in_saved_agents(tmp_path, capsys):
    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r1")
    ag = json.loads((out / "agents.json").read_text(encoding="utf-8"))
    ag[0]["name"], ag[1]["stance"] = "  ", "x"
    (out / "agents.json").write_text(json.dumps(ag), encoding="utf-8")
    assert main(["interview", str(out), "--agent", "0", "--ask", "hi", "--mock"]) == 0
    assert "Respondent 0" in capsys.readouterr().out
    assert main(["interview", str(out), "--agent", "1", "--ask", "hi", "--mock"]) == 2
    assert "stance must be a number" in capsys.readouterr().err
    ag[1]["stance"] = float("nan")  # json.dumps writes NaN, json.loads reads it back
    (out / "agents.json").write_text(json.dumps(ag), encoding="utf-8")
    assert main(["interview", str(out), "--agent", "1", "--ask", "hi", "--mock"]) == 2
    assert "stance must be a number" in capsys.readouterr().err


@pytest.mark.parametrize("fname,mutate,msg", [
    ("summary.json", lambda d: d.update(final_support="x"), "final_support must be a number"),
    ("summary.json", lambda d: d.update(segments=[1]), "segments must be an object"),
    ("summary.json", lambda d: d.update(top_posts=[{"x": 1}]), "top_posts[0] is missing"),
    ("summary.json", lambda d: d.update(proposition=5), "proposition must be text"),
    ("timeline.json", lambda d: d[0].update(support=None), "support must be a number"),
    ("summary.json", lambda d: d.update(final_support=float("nan")), "final_support must be a number"),
    ("timeline.json", lambda d: d[0].update(support=float("inf")), "support must be a number"),
    ("timeline.json", lambda d: d.clear(), "has no rounds"),
    ("summary.json", lambda d: d.update(tipping_round="2 | x\ny"), "tipping_round must be a number or null"),
])
def test_report_rejects_wrongly_typed_run_files(tmp_path, capsys, fname, mutate, msg):
    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r1")
    data = json.loads((out / fname).read_text(encoding="utf-8"))
    mutate(data)
    (out / fname).write_text(json.dumps(data), encoding="utf-8")
    assert main(["report", str(out), "--mock"]) == 2
    err = capsys.readouterr().err
    assert msg in err and "Traceback" not in err


def test_markdown_tables_survive_pipes_and_newlines(tmp_path):
    from zerkalo.report import md_cell
    assert md_cell("a | b\nc") == r"a \| b c"
    sc = small()
    sc.proposition = "Close the street | on weekends\nfor good"
    sc.premise = Premise(label="P", text="Line one\n\nline | two")
    run(compare(sc, MockLLM(), tmp_path / "cmp"))
    rows = [l for l in (tmp_path / "cmp" / "comparison.md").read_text(encoding="utf-8").splitlines() if l.startswith("| ")]
    assert len(rows) >= 3 and all(r.replace(r"\|", "").count("|") == 9 for r in rows)
    out = tmp_path / "cmp" / "P"
    assert main(["report", str(out), "--mock"]) == 0
    md = (out / "report.md").read_text(encoding="utf-8")
    assert r"Close the street \| on weekends for good" in md and r"Line one line \| two" in md


def test_report_rejects_non_text_premise_fields(tmp_path, capsys):
    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r1")
    data = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    data["premise"] = {"label": "A", "text": 5}
    (out / "summary.json").write_text(json.dumps(data), encoding="utf-8")
    assert main(["report", str(out), "--mock"]) == 2
    err = capsys.readouterr().err
    assert "premise text must be text" in err and "Traceback" not in err


def test_blank_and_repeated_segment_names_stay_separate():
    from zerkalo.config import SegmentSpec
    from zerkalo.schemas import Segment, WorldModel
    from zerkalo.world import normalise
    seg = lambda name: Segment(name=name, share=1, description="", baseline_stance=0, susceptibility=0.5)
    w = normalise(WorldModel(summary="", key_facts=[], stakeholders=[], fault_lines=[],
                             segments=[seg("Drivers"), seg(" Drivers "), seg("  "), seg("Drivers")]))
    assert [s.name for s in w.segments] == ["Drivers", "Drivers (2)", "Segment 3", "Drivers (3)"]
    sc = small()
    sc.segments = [SegmentSpec(name="a", share=0.5, baseline_stance=0.9), SegmentSpec(name="a", share=0.5, baseline_stance=-0.9)]
    s = run(Simulation(sc, MockLLM()).run()).summary()
    assert set(s["segments"]) == {"a", "a (2)"} and sum(v["n"] for v in s["segments"].values()) == 120


def test_premise_after_last_round_is_warned(tmp_path, capsys):
    import yaml
    data = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    data.update(n_agents=60, n_llm_agents=4, rounds=3, variants=[], seed_files=[])
    data["premise"]["inject_round"] = 5
    f = tmp_path / "late.yaml"
    f.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert main(["run", str(f), "--mock", "--out", str(tmp_path / "o")]) == 0
    assert "injected in round 5 but the run has only 3 rounds" in capsys.readouterr().err
    assert main(["run", str(f), "--mock", "--rounds", "6", "--out", str(tmp_path / "o2")]) == 0
    assert "injected in round" not in capsys.readouterr().err


def test_interview_prompt_survives_odd_saved_memory():
    from zerkalo.interview import system_for
    base = {"name": "A B", "age": 30, "occupation": "x", "city": "y", "segment": "s", "initial_stance": 0, "stance": 0.5}
    assert "- went to a rally" in system_for({**base, "memory": "went to a rally"}, "p")
    assert "(no notable activity)" in system_for({**base, "memory": None}, "p")
    assert "(no notable activity)" in system_for({**base, "memory": 5}, "p")


def test_report_on_compare_folder_points_to_variant_runs(tmp_path, capsys):
    sc = small()
    out = tmp_path / "cmp"
    run(compare(sc, MockLLM(), out))
    assert main(["report", str(out), "--mock"]) == 2
    err = capsys.readouterr().err
    assert "is a compare folder" in err and "baseline" in err
    assert main(["interview", str(out), "--agent", "0", "--ask", "hi", "--mock"]) == 2
    assert "is a compare folder" in capsys.readouterr().err


def test_interview_empty_ask_does_not_prompt(tmp_path, monkeypatch, capsys):
    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "2", "--out", str(tmp_path)]) == 0
    out = next(p for p in tmp_path.rglob("summary.json")).parent
    monkeypatch.setattr("builtins.input", lambda *_: (_ for _ in ()).throw(AssertionError("prompted")))
    capsys.readouterr()
    for blank in ("", "   "):
        assert main(["interview", str(out), "--agent", "0", "--ask", blank, "--mock"]) == 2
        assert "--ask needs a question" in capsys.readouterr().err


def test_compare_honours_rounds_flag(tmp_path):
    import json
    assert main(["compare", str(EXAMPLE), "--mock", "--rounds", "2", "--out", str(tmp_path)]) == 0
    timelines = list(tmp_path.rglob("timeline.json"))
    assert timelines
    for t in timelines:
        data = json.loads(t.read_text(encoding="utf-8"))
        assert len(data) <= 3  # baseline round 0 + 2 rounds at most


def test_llm_fallbacks_are_reproducible_regardless_of_completion_order():
    """Failed LLM agents fall back to the rule model; network timing must not change the run."""
    import random as _random
    from zerkalo.llm import ZerkaloLLMError
    from zerkalo.schemas import AgentAction

    class FlakyLLM(MockLLM):
        def __init__(self, jitter_seed):
            super().__init__()
            self._jitter = _random.Random(jitter_seed)

        async def structured(self, system, prompt, schema, *, role, hint=None):
            if schema is AgentAction:
                await asyncio.sleep(self._jitter.random() * 0.002)  # completion order differs per run
                raise ZerkaloLLMError("simulated outage")
            return await super().structured(system, prompt, schema, role=role, hint=hint)

    def go(jitter_seed):
        sc = small()
        sc.rounds = 4
        res = run(Simulation(sc, FlakyLLM(jitter_seed)).run())
        assert res.failures > 0
        return res.summary(), [(p.author, p.kind, p.stance) for p in res.posts]

    assert go(1) == go(2)


def test_run_dir_is_unique_bounded_and_never_blank(tmp_path, monkeypatch):
    import datetime as dt
    from zerkalo import simulation
    from zerkalo.simulation import run_dir

    class Frozen(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 10, 0, 30, 0)
    monkeypatch.setattr(simulation, "datetime", Frozen)
    sc = small()
    first = run_dir(tmp_path, sc)
    assert first.is_dir()  # claimed on return: a second process cannot pick the same name
    second = run_dir(tmp_path, sc)  # same second: must not reuse the folder
    assert second != first and second.name == first.name + "-2" and second.is_dir()
    sc.name = "   "
    assert run_dir(tmp_path, sc).name.endswith("-run")
    sc.name = "x" * 500 + " / ?"
    assert len(run_dir(tmp_path, sc).name) < 90


def test_failed_forecast_keeps_the_run_and_says_how_to_retry(tmp_path, monkeypatch, capsys):
    from zerkalo.llm import ZerkaloLLMError

    async def broken(path, llm):
        raise ZerkaloLLMError("rate limited after retries")
    monkeypatch.setattr("zerkalo.cli.generate", broken)
    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "2", "--out", str(tmp_path / "r")]) == 1
    err = capsys.readouterr().err
    saved = next((tmp_path / "r").rglob("summary.json")).parent
    assert f"zerkalo report {saved}" in err
    assert main(["compare", str(EXAMPLE), "--mock", "--rounds", "2", "--report", "--out", str(tmp_path / "c")]) == 1
    out, err = capsys.readouterr()
    assert "Best:" in out  # the comparison itself is still printed
    variants = [p.parent for p in (tmp_path / "c").rglob("summary.json")]
    assert variants and all(f"zerkalo report {v}" in err for v in variants)


def test_client_segments_are_binding_over_the_world_model():
    from zerkalo.config import Scenario
    from zerkalo.schemas import Segment, WorldModel
    from zerkalo.world import _prompt, build_world

    class Drifting:  # a model that renames, re-shares and re-estimates the client's segments
        async def structured(self, system, prompt, schema, *, role, hint=None):
            seg = lambda n, sh, b, su: Segment(name=n, share=sh, description="model", baseline_stance=b, susceptibility=su)
            return WorldModel(summary="", key_facts=[], stakeholders=[], fault_lines=[],
                              segments=[seg("drivers  & commuters", 0.9, 0.7, 0.9), seg("Invented", 0.1, 0, 0.5)])

    sc = Scenario(name="t", proposition="p", segments=[
        {"name": "Drivers & commuters", "share": 0.25, "baseline_stance": -0.45},
        {"name": "Cyclists", "share": 0.75, "susceptibility": 0.2}])
    assert "baseline_stance -0.45" in _prompt(sc, "") and "susceptibility 0.2" in _prompt(sc, "")
    segs = run(build_world(sc, Drifting())).segments
    assert [(s.name, s.share) for s in segs] == [("Drivers & commuters", 0.25), ("Cyclists", 0.75)]
    assert segs[0].baseline_stance == -0.45 and segs[0].susceptibility == 0.9  # client value; model estimate
    assert segs[1].baseline_stance == 0.0 and segs[1].susceptibility == 0.2   # unmatched: client/defaults
    assert segs[0].description == "model"


def test_usage_is_per_run_and_counts_fallback_providers(tmp_path):
    from zerkalo.llm import Usage
    from zerkalo.simulation import chain_usage

    class Head(MockLLM):  # chain head whose fallback provider also spent tokens
        pass
    llm = Head()
    llm.fallback = type("Next", (), {"usage": Usage(calls=2, input_tokens=50), "fallback": None})()
    assert chain_usage(llm) == {"calls": 2, "input_tokens": 50, "output_tokens": 0}

    sc = small()
    sc.rounds = 3
    shared = MockLLM()
    results = run(compare(sc, shared, tmp_path))
    calls = [r.usage["calls"] for r in results]
    assert len(results) > 2 and all(c > 0 for c in calls)
    # each variant reports only its own calls: a running total would sum to more than was ever made
    assert sum(calls) <= shared.usage.calls


def test_llm_actions_only_touch_posts_in_the_feed_and_text_is_bounded():
    from zerkalo.schemas import AgentAction
    from zerkalo.simulation import MAX_TEXT, Post

    feed = [Post(3, 1, 7, "x", "post", "hi", 0.5)]
    act = AgentAction(action="like", target_post_id=0, text="  " + "y" * 5000, new_stance=0.1, reasoning="r" * 900)
    clean = Simulation._sanitise(act, feed)
    assert clean.target_post_id is None and len(clean.text) == MAX_TEXT and len(clean.reasoning) == 300
    assert Simulation._sanitise(act.model_copy(update={"target_post_id": 3, "text": "   "}), feed).target_post_id == 3
    assert Simulation._sanitise(act.model_copy(update={"text": "   "}), feed).text is None


@pytest.mark.parametrize("damage", [{"fault_lines": [1, None, "x"]}, {"fault_lines": "one line"}, {"summary": None},
                                    {"fault_lines": None}])
def test_report_tolerates_damaged_world_context(tmp_path, damage):
    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r1")
    world = json.loads((out / "world.json").read_text(encoding="utf-8"))
    world.update(damage)
    (out / "world.json").write_text(json.dumps(world), encoding="utf-8")
    assert main(["report", str(out), "--mock"]) == 0


def test_report_and_interview_reuse_the_runs_saved_models(tmp_path, monkeypatch):
    from zerkalo import cli

    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r1")
    sc = json.loads((out / "scenario.json").read_text(encoding="utf-8"))
    sc["models"]["analyst"] = "my-analyst"
    (out / "scenario.json").write_text(json.dumps(sc), encoding="utf-8")
    seen = []
    real = cli.make_llm
    monkeypatch.setattr(cli, "make_llm", lambda models, mock, *a: seen.append(models.analyst) or real(models, mock, *a))
    assert main(["report", str(out), "--mock"]) == 0
    assert main(["interview", str(out), "--agent", "0", "--ask", "hi", "--mock"]) == 0
    assert seen == ["my-analyst", "my-analyst"]
    sc["models"] = {"concurrency": 0}  # damaged record: defaults, not a crash
    (out / "scenario.json").write_text(json.dumps(sc), encoding="utf-8")
    assert cli._saved_models(out).concurrency >= 1


def test_report_warns_when_scenario_file_is_for_another_run(tmp_path, capsys):
    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r1")
    other = tmp_path / "other.yaml"
    other.write_text(EXAMPLE.read_text(encoding="utf-8").replace("name:", "name: other-", 1), encoding="utf-8")
    capsys.readouterr()
    assert main(["report", str(out), "--mock", "--scenario", str(EXAMPLE)]) == 0
    assert "this run was made from" not in capsys.readouterr().err
    assert main(["report", str(out), "--mock", "--scenario", str(other)]) == 0
    assert "this run was made from" in capsys.readouterr().err


def test_unusable_out_fails_before_the_simulation(tmp_path, monkeypatch, capsys):
    blocker = tmp_path / "afile"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setattr(Simulation, "setup", lambda self: (_ for _ in ()).throw(AssertionError("simulated anyway")))
    for cmd in ("run", "compare"):
        assert main([cmd, str(EXAMPLE), "--mock", "--rounds", "1", "--out", str(blocker)]) == 1
        assert "file error" in capsys.readouterr().err
    monkeypatch.undo()
    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "1", "--out", str(tmp_path / "new" / "dir")]) == 0


def test_interactive_interview_survives_one_failed_answer(tmp_path, monkeypatch, capsys):
    from zerkalo import cli
    from zerkalo.llm import ZerkaloLLMError

    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r1")
    questions = iter(["first?", "second?", ""])
    monkeypatch.setattr("builtins.input", lambda *_: next(questions))
    seen = []

    async def flaky(path, agent_id, history, llm, agent=None, proposition=None):
        seen.append([m["content"] for m in history])
        if len(seen) == 1:
            raise ZerkaloLLMError("rate limited")
        return "fine"

    monkeypatch.setattr(cli, "ask", flaky)
    assert main(["interview", str(out), "--agent", "0", "--mock"]) == 0
    assert seen == [["first?"], ["second?"]]  # the failed turn is not replayed
    assert "rate limited" in capsys.readouterr().err
    monkeypatch.setattr(cli, "ask", lambda *a: (_ for _ in ()).throw(ZerkaloLLMError("down")))
    assert main(["interview", str(out), "--agent", "0", "--ask", "hi", "--mock"]) == 1


def test_interview_sends_only_recent_exchanges(tmp_path):
    from zerkalo.interview import MAX_EXCHANGES, ask

    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r1")
    sent = []

    class Spy:
        async def text(self, system, messages, *, role, hint=None):
            sent.append(messages)
            return "ok"

    history = []
    for i in range(MAX_EXCHANGES + 5):
        history += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "a"}]
    history.append({"role": "user", "content": "last"})
    run(ask(out, 0, history, Spy()))
    assert len(sent[0]) == 2 * MAX_EXCHANGES - 1
    assert sent[0][0]["role"] == "user" and sent[0][-1]["content"] == "last"



def test_interview_reply_lone_surrogate_is_replaced(tmp_path):
    from zerkalo.interview import ask

    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r1")

    class Odd:
        async def text(self, system, messages, *, role, hint=None):
            return "half an emoji " + chr(0xD83D)

    reply = run(ask(out, 0, [{"role": "user", "content": "hi"}], Odd()))
    assert reply == "half an emoji �"
    reply.encode("utf-8")

def test_interview_question_lone_surrogate_is_replaced_before_sending(tmp_path):
    # input() hands back a lone surrogate for an undecodable pasted byte (surrogateescape);
    # no UTF-8 request body can carry it, so every later turn of the session failed too.
    import json as _json

    from zerkalo.interview import ask

    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r1")
    sc = _json.loads((out / "scenario.json").read_text(encoding="utf-8"))
    sc["proposition"] += chr(0xD800)  # a "\ud800" escape in a hand-edited scenario.json
    (out / "scenario.json").write_text(_json.dumps(sc), encoding="utf-8")
    sent = []

    class Spy:
        async def text(self, system, messages, *, role, hint=None):
            sent.append((system, messages))
            return "ok"

    history = [{"role": "user", "content": "bad byte " + chr(0xDCFF)}]
    run(ask(out, 0, history, Spy()))
    system, messages = sent[0]
    system.encode("utf-8")
    assert messages[0]["content"] == "bad byte �"
    assert history[0]["content"].endswith(chr(0xDCFF))  # the caller's list is not mutated


def test_report_survives_lone_surrogates_in_hand_edited_run_files(tmp_path):
    # A "\ud800" escape decodes to a lone surrogate: the report crashed writing report.md.
    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r")
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    s["scenario"] += chr(0xD800)
    s["segments"] = {k + chr(0xDC00): v for k, v in s["segments"].items()}
    (out / "summary.json").write_text(json.dumps(s), encoding="utf-8")
    w = json.loads((out / "world.json").read_text(encoding="utf-8"))
    w["summary"] = "world " + chr(0xDBFF)
    (out / "world.json").write_text(json.dumps(w), encoding="utf-8")
    run(generate(out, MockLLM()))
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "�" in md and (out / "report.html").exists()


def test_report_rerun_failure_leaves_previous_report_whole(tmp_path, monkeypatch):
    import zerkalo.report as report_mod

    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r")
    run(generate(out, MockLLM()))
    before = {f: (out / f).read_text(encoding="utf-8") for f in ("forecast.json", "report.md", "report.html")}

    def boom(*a, **k):
        raise RuntimeError("render failed")

    real_write_forecast = report_mod.write_forecast

    async def different_forecast(*a, **k):
        fc = await real_write_forecast(*a, **k)
        return fc.model_copy(update={"headline": "A different headline"})

    monkeypatch.setattr(report_mod, "write_forecast", different_forecast)
    monkeypatch.setattr(report_mod, "to_html", boom)
    with pytest.raises(RuntimeError):
        run(generate(out, MockLLM()))
    assert {f: (out / f).read_text(encoding="utf-8") for f in before} == before
    assert not list(out.glob(".*.tmp"))


def test_interactive_interview_reads_agents_json_once(tmp_path, monkeypatch, capsys):
    import zerkalo.interview as interview_mod

    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "2", "--out", str(tmp_path)]) == 0
    out = next(p for p in tmp_path.rglob("summary.json")).parent
    loads = []
    real = interview_mod.load_agent

    def counting(*a, **k):
        loads.append(1)
        return real(*a, **k)

    monkeypatch.setattr(interview_mod, "load_agent", counting)
    monkeypatch.setattr("zerkalo.cli.load_agent", counting)
    answers = iter(["why?", "and now?", "last one", ""])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    assert main(["interview", str(out), "--agent", "0", "--mock"]) == 0
    assert len(loads) == 1


def test_report_and_interview_on_the_out_folder_point_at_a_run(tmp_path, capsys):
    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "2", "--out", str(tmp_path)]) == 0
    run_name = next(p for p in tmp_path.iterdir() if (p / "summary.json").is_file()).name
    capsys.readouterr()
    assert main(["report", str(tmp_path), "--mock"]) == 2
    assert f"pass one, e.g. {tmp_path / run_name}" in capsys.readouterr().err
    assert main(["interview", str(tmp_path), "--agent", "0", "--ask", "hi", "--mock"]) == 2
    assert "holds 1 run folder(s)" in capsys.readouterr().err


def test_premise_reach_matters_when_injected_in_round_one():
    """With inject_round 1 the premise is the only post, so it used to fill every agent's trending
    slot: reach 0, 0.05 and 0.5 all gave the same exposure, which made reach A/B tests meaningless."""
    from zerkalo.config import Scenario

    def exposure(reach):
        sc = Scenario(name="t", proposition="p", n_agents=200, n_llm_agents=0, rounds=6, active_fraction=1,
                      premise=Premise(text="Close the ring", reach=reach, inject_round=1))
        sim = Simulation(sc, MockLLM(seed=7))
        run(sim.setup())
        return run(sim.run()).timeline[-1]["exposed"]

    assert exposure(0.0) == 0.0  # nobody follows the source, nobody engaged: nobody sees it
    assert exposure(0.05) <= exposure(0.5)
    assert exposure(0.05) > 0


def test_run_files_with_bom_load_and_unreadable_ones_are_rundata_errors(tmp_path):
    from zerkalo.rundata import RunDataError, read_json

    f = tmp_path / "summary.json"
    f.write_text('{"a": 1}', encoding="utf-8-sig")  # as PowerShell / Notepad re-save it
    assert read_json(f, dict) == {"a": 1}
    d = tmp_path / "timeline.json"
    d.mkdir()  # a folder where the file should be
    with pytest.raises(RunDataError, match="cannot be read"):
        read_json(d, list)
    with pytest.raises(FileNotFoundError):
        read_json(tmp_path / "missing.json", dict)


def test_memory_names_a_post_only_for_actions_on_it():
    from zerkalo.schemas import AgentAction
    from zerkalo.simulation import Post

    sim = Simulation(small(), MockLLM())
    run(sim.setup())
    a = sim.agents[0]
    posts = [Post(0, 1, 99, "Ivan", "post", "hello", 0.5)]
    sim._apply(a, AgentAction(action="post", target_post_id=0, text="mine", new_stance=0.1, reasoning=""), posts, 2, {})
    assert "post [0]" not in a.memory[-1] and a.memory[-1].startswith("round 2: you post;")
    sim._apply(a, AgentAction(action="like", target_post_id=0, text=None, new_stance=0.1, reasoning=""), posts, 2, {})
    assert "you like post [0] by Ivan" in a.memory[-1]


def test_memory_does_not_claim_an_action_that_did_not_happen():
    from zerkalo.schemas import AgentAction
    from zerkalo.simulation import Post

    sim = Simulation(small(), MockLLM())
    run(sim.setup())
    a = sim.agents[0]
    a.stance, a.memory = 0.1, []
    posts = [Post(0, 1, 99, "Ivan", "post", "hello", 0.5)]
    # No text, no target: no post is made and the likes stay at 0, so nothing is remembered.
    for act in (AgentAction(action="post", target_post_id=None, text=None, new_stance=0.1, reasoning=""),
                AgentAction(action="like", target_post_id=None, text=None, new_stance=0.1, reasoning=""),
                AgentAction(action="repost", target_post_id=None, text=None, new_stance=0.1, reasoning=""),
                AgentAction(action="comment", target_post_id=0, text=None, new_stance=0.1, reasoning="")):
        sim._apply(a, act, posts, 2, {})
    assert a.memory == [] and len(posts) == 1 and posts[0].likes == posts[0].comments == 0
    # A real stance move is still remembered, but as what happened, not as a like.
    sim._apply(a, AgentAction(action="like", target_post_id=None, text=None, new_stance=0.5, reasoning="r"), posts, 3, {})
    assert a.memory == ["round 3: you ignore; stance +0.10 → +0.50 (r)"]


def test_engagement_on_a_repost_is_credited_to_the_original():
    from zerkalo.schemas import AgentAction
    from zerkalo.simulation import Post

    sim = Simulation(small(), MockLLM())
    run(sim.setup())
    a, b, c = sim.agents[:3]
    posts = [Post(0, 1, 99, "Ivan", "post", "hello", 0.5, root=0)]
    act = lambda kind, tgt, text=None: AgentAction(action=kind, target_post_id=tgt, text=text, new_stance=0.1, reasoning="")
    sim._apply(a, act("repost", 0), posts, 2, {})
    sim._apply(b, act("repost", 1), posts, 3, {})  # a repost of the repost reposts the original
    assert posts[2].parent == 0 and posts[2].text == "hello"
    sim._apply(c, act("like", 2), posts, 3, {})
    sim._apply(c, act("comment", 1, "no"), posts, 3, {})
    assert (posts[0].reposts, posts[0].likes, posts[0].comments) == (2, 1, 1)
    assert posts[1].engagement == posts[2].engagement == 0 and posts[3].parent == 0
    assert "you like post [0] by Ivan" in c.memory[-2]


def test_no_liking_or_reposting_ones_own_post_through_a_repost():
    from zerkalo.schemas import AgentAction
    from zerkalo.simulation import Post

    sim = Simulation(small(), MockLLM())
    run(sim.setup())
    a, b = sim.agents[:2]
    posts = [Post(0, 1, a.id, a.name, "post", "mine", 0.5, root=0)]
    act = lambda kind, tgt, text=None: AgentAction(action=kind, target_post_id=tgt, text=text, new_stance=a.stance, reasoning="")
    sim._apply(b, act("repost", 0), posts, 2, {})
    sim._apply(a, act("like", 1), posts, 3, {})
    sim._apply(a, act("repost", 1), posts, 3, {})
    assert (posts[0].likes, posts[0].reposts, len(posts)) == (0, 1, 2)
    sim._apply(a, act("comment", 1, "thanks"), posts, 3, {})  # answering in one's own thread is fine
    assert posts[0].comments == 1


def test_a_fork_of_a_finished_run_starts_from_the_public_as_built():
    sc = small()
    base = Simulation(sc, MockLLM())
    run(base.setup())
    fresh = run(base.fork(sc.premise).run())
    run(base.run())  # the base's agents now hold final stances and memory
    again = run(base.fork(sc.premise).run())
    assert again.timeline == fresh.timeline and again.summary()["segments"] == fresh.summary()["segments"]


def test_llm_feed_shows_a_repost_with_its_originals_counts():
    from zerkalo.simulation import Post

    class Capture(MockLLM):
        async def structured(self, system, prompt, schema, *, role, hint=None):
            self.prompt = prompt
            return await super().structured(system, prompt, schema, role=role, hint=hint)

    llm = Capture()
    sim = Simulation(small(), llm)
    run(sim.setup())
    sim._posts = [Post(0, 1, 99, "Ivan", "post", "hello", 0.5, root=0, likes=4, reposts=3),
                  Post(1, 2, 98, "Olga", "repost", "hello", 0.5, parent=0, root=0)]
    run(sim._llm_decide(sim.agents[0], [sim._posts[1]], None, 0.0))
    assert "[1] Olga (reposted): hello  (4 likes, 3 reposts)" in llm.prompt


def test_tipping_round_is_never_before_the_premise_entered():
    sc = small()
    res = run(Simulation(sc, MockLLM()).run())
    pr = res.premise
    assert pr is not None
    # Support wobbles up before the premise exists, then only falls: no round tipped toward the goal.
    tl = [{"support": s} for s in (0.30, 0.34, 0.34, 0.33, 0.31)]
    res.timeline = [dict(res.timeline[0], **tl[0])] + [dict(res.timeline[-1], **t) for t in tl[1:]]
    res.premise = pr.model_copy(update={"inject_round": 2})
    assert res.summary()["tipping_round"] is None
    res.timeline[3]["support"] = 0.36  # round 3 gains +2 points after round 2's injection
    assert res.summary()["tipping_round"] == 3
    res.premise = None  # a baseline still reports its biggest organic gain
    assert res.summary()["tipping_round"] == 1


def test_compare_rejects_label_comparison_md_before_running(tmp_path):
    sc = small()
    sc.n_agents, sc.rounds = 12, 1
    sc.premise = Premise(label="Comparison.md", text="one", stance=0.2)
    with pytest.raises(ValueError, match="comparison table"):
        run(compare(sc, MockLLM(), tmp_path / "cmp"))
    assert list((tmp_path / "cmp").rglob("summary.json")) == []


def test_premise_kept_when_a_variant_shares_only_its_text():
    """Same message, different reach is the usual A/B; matching on text alone dropped the premise."""
    sc = small()
    sc.premise = Premise(label="A", text="same", reach=0.1)
    sc.variants = [Premise(label="B", text="same", reach=0.9)]
    assert [p.label for p in sc.all_premises()] == ["A", "B"]
    sc.variants = [Premise(label="A", text="same", reach=0.1)]  # an exact repeat is still one run
    assert [p.label for p in sc.all_premises()] == ["A"]


def test_run_warns_when_scenario_has_only_variants(tmp_path, capsys):
    f = tmp_path / "s.yaml"
    f.write_text("name: x\nproposition: p\nn_agents: 10\nn_llm_agents: 0\nrounds: 1\n"
                 "variants: [{label: B, text: hello}]\n", encoding="utf-8")
    assert main(["run", str(f), "--mock", "--out", str(tmp_path / "o")]) == 0
    assert "variants but no premise" in capsys.readouterr().err


def test_run_usage_includes_its_own_setup_but_forks_do_not():
    from zerkalo.simulation import chain_usage

    sc = small()
    sc.n_agents, sc.rounds = 30, 2
    llm = MockLLM()
    sim = Simulation(sc, llm)
    run(sim.setup())
    res = run(sim.run())
    assert res.usage == chain_usage(llm)  # world + personas + rounds: everything this run spent
    before = chain_usage(llm)
    forked = run(sim.fork(None).run())
    after = chain_usage(llm)
    assert forked.usage == {k: v - before.get(k, 0) for k, v in after.items()}


def test_newline_in_scenario_name_keeps_markdown_headings_whole(tmp_path, capsys):
    from zerkalo.compare import table

    sc = small()
    sc.name, sc.proposition = "Ring\n# injected", "Close\nthe ring"
    sc.n_agents, sc.rounds = 12, 1
    res = run(Simulation(sc, MockLLM()).run())
    md = table(sc, [res])
    assert md.startswith("# Zerkalo™ comparison — Ring # injected\n") and "support for: Close the ring\n" in md
    assert main(["init", "  "]) == 2 and "needs a folder name" in capsys.readouterr().err


def test_atomic_writes_get_the_normal_file_mode(tmp_path):
    import os
    import stat

    from zerkalo.rundata import write_text_atomic

    plain, atomic = tmp_path / "plain.md", tmp_path / "atomic.md"
    plain.write_text("x", encoding="utf-8")
    write_text_atomic(atomic, "x")
    # mkstemp's 0600 used to leave reports owner-only on POSIX; match what write_text gives.
    assert stat.S_IMODE(os.stat(atomic).st_mode) == stat.S_IMODE(os.stat(plain).st_mode)


def test_cli_compare_notes_llm_fallbacks(tmp_path, capsys, monkeypatch):
    """`run` reports agent decisions that fell back to the rule model; `compare` hid them."""
    from zerkalo import cli
    from zerkalo.llm import ZerkaloLLMError
    from zerkalo.schemas import AgentAction

    class Flaky(MockLLM):
        async def structured(self, system, prompt, schema, *, role, hint=None):
            if schema is AgentAction:
                raise ZerkaloLLMError("simulated outage")
            return await super().structured(system, prompt, schema, role=role, hint=hint)

    monkeypatch.setattr(cli, "make_llm", lambda *a, **k: Flaky())
    (tmp_path / "s.yaml").write_text(
        "name: x\nproposition: y\nn_agents: 30\nn_llm_agents: 5\nrounds: 2\npremise:\n  label: a\n  text: t\n",
        encoding="utf-8")
    assert main(["compare", str(tmp_path / "s.yaml"), "--mock", "--out", str(tmp_path / "o")]) == 0
    err = capsys.readouterr().err
    assert "note: baseline:" in err and "note: a:" in err and "fell back to the rule model" in err


def test_saved_models_read_a_scenario_json_with_bom(tmp_path):
    from zerkalo.cli import _saved_models, _saved_scenario_name
    (tmp_path / "scenario.json").write_text(json.dumps({"name": "n", "models": {"analyst": "custom-analyst"}}),
                                            encoding="utf-8-sig")
    assert _saved_models(tmp_path).analyst == "custom-analyst"
    assert _saved_scenario_name(tmp_path) == "n"


def test_report_markdown_keeps_model_headline_and_bullets_on_one_line():
    from zerkalo.report import to_markdown
    from zerkalo.schemas import ForecastReport

    sc = small()
    res = run(Simulation(sc, MockLLM()).run())
    fc = run(MockLLM().structured("s", "p", ForecastReport, role="analyst", hint={"metrics": res.summary()}))
    fc.headline = "Support rises\n\nslightly"
    fc.key_drivers = ["one\n\n# not a heading", "two"]
    md = to_markdown(res.summary(), fc)
    assert "**Support rises slightly**" in md
    assert "- one # not a heading\n- two" in md and "\n# not a heading" not in md


def test_load_agent_ignores_boolean_id(tmp_path):
    import json as _json

    from zerkalo.interview import load_agent

    agent = {"name": "A", "age": 30, "occupation": "x", "city": "y", "segment": "s",
             "initial_stance": 0.0, "stance": 0.1}
    (tmp_path / "agents.json").write_text(_json.dumps([{**agent, "id": True}, {**agent, "id": 1, "name": "B"}]),
                                         encoding="utf-8")
    assert load_agent(tmp_path, 1)["name"] == "B"


def test_failed_compare_leaves_no_empty_run_folder(tmp_path, monkeypatch):
    from zerkalo import cli
    from zerkalo.llm import ZerkaloLLMError

    async def boom(*a, **k):
        raise ZerkaloLLMError("rate limited")
    monkeypatch.setattr(cli, "compare", boom)
    assert main(["compare", str(EXAMPLE), "--mock", "--rounds", "2", "--out", str(tmp_path)]) == 1
    assert list(tmp_path.iterdir()) == []  # the claimed folder is released when nothing was saved


def test_resave_failure_keeps_the_previous_run_files_whole(tmp_path, monkeypatch):
    # A save interrupted part-way must leave each run file either old or new, never truncated.
    import zerkalo.rundata as rundata

    res = run(Simulation(small(), MockLLM()).run())
    out = res.save(tmp_path / "r1")
    before = (out / "summary.json").read_text(encoding="utf-8")
    real_replace = rundata.os.replace

    def failing_replace(src, dst):
        if Path(dst).name == "summary.json":
            raise OSError("disk full")
        return real_replace(src, dst)

    monkeypatch.setattr(rundata.os, "replace", failing_replace)
    res.premise = Premise(label="later", text="A different premise.", source="x")
    with pytest.raises(OSError):
        res.save(out)
    monkeypatch.undo()
    assert (out / "summary.json").read_text(encoding="utf-8") == before
    json.loads(before)
    assert not [p.name for p in out.iterdir() if p.name.endswith(".tmp")]


def test_json_nested_thousands_deep_is_bad_data_not_a_crash(tmp_path, monkeypatch):
    # json raises RecursionError (not a ValueError) for this, which every handler missed.
    from zerkalo.provider_config import parse_specs
    from zerkalo.providers import json_from_text
    from zerkalo.rundata import RunDataError, read_json
    from zerkalo.settings import GeoSettingsError, load_settings

    deep = "[" * 20_000
    f = tmp_path / "summary.json"
    f.write_text(deep, encoding="utf-8")
    with pytest.raises(RunDataError, match="nested too deeply"):
        read_json(f, dict)
    monkeypatch.setenv("ZERKALO_SETTINGS_PATH", str(f))
    assert load_settings().geo_routing is False
    with pytest.raises(GeoSettingsError):
        load_settings(strict=True)
    warnings = []
    assert parse_specs(deep, warnings.append) == [] and warnings
    with pytest.raises(ValueError):
        json_from_text("{" + '"a":{' * 20_000)
    assert json_from_text('prose {"ok": 1} then {"a":' + '{"a":' * 20_000) == {"ok": 1}


def test_a_folder_where_a_file_should_be_is_named_plainly(tmp_path, monkeypatch, capsys):
    from zerkalo.cli import main
    from zerkalo.rundata import write_text_atomic
    from zerkalo.settings import GeoSettingsError, load_settings

    folder = tmp_path / "settings.json"
    folder.mkdir()
    # Windows used to say "Access is denied" about a hidden temp file instead of the real path.
    with pytest.raises(IsADirectoryError) as info:
        write_text_atomic(folder, "x")
    assert info.value.filename == str(folder) and "folder" in info.value.strerror
    assert list(folder.iterdir()) == [] and [p.name for p in tmp_path.iterdir()] == ["settings.json"]

    monkeypatch.setenv("ZERKALO_SETTINGS_PATH", str(folder))
    monkeypatch.delenv("INFINITUM_GEO_ENABLED", raising=False)
    assert load_settings().geo_routing is False
    with pytest.raises(GeoSettingsError, match="is a folder"):
        load_settings(strict=True)
    assert main(["settings"]) == 2 and "is a folder" in capsys.readouterr().err
    assert main(["settings", "--geo-routing"]) == 1
    err = capsys.readouterr().err
    assert str(folder) in err and ".tmp" not in err


def test_ensure_dir_names_the_file_in_the_way(tmp_path):
    from zerkalo.rundata import ensure_dir

    blocker = tmp_path / "file"
    blocker.write_text("x")
    for target in (blocker, blocker / "sub" / "deeper"):
        with pytest.raises(NotADirectoryError) as e:
            ensure_dir(target)
        assert e.value.filename == str(blocker)
        assert "a file is in the way" in e.value.strerror
    made = ensure_dir(tmp_path / "a" / "b")
    assert made.is_dir() and ensure_dir(made) == made  # existing folder is fine


def test_out_or_init_on_a_file_reports_the_file_not_a_windows_error(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    for args in (["run", str(EXAMPLE), "--mock", "--out", str(blocker)],
                 ["run", str(EXAMPLE), "--mock", "--out", str(blocker / "sub")],
                 ["compare", str(EXAMPLE), "--mock", "--out", str(blocker)],
                 ["init", str(blocker)]):
        assert main(args) == 1
        err = capsys.readouterr().err
        assert f"file error: {blocker}: a file is in the way of this folder" in err
    assert blocker.read_text() == "x"


def test_interview_on_a_folder_that_is_not_a_run_names_the_missing_file(tmp_path, capsys):
    rc = main(["interview", str(tmp_path), "--agent", "1", "--ask", "hi", "--mock"])
    assert rc == 2
    assert "agents.json" in capsys.readouterr().err


@pytest.mark.parametrize("content", [None, "{bad", "[]", "{}", '{"proposition": "  "}'])
def test_interview_checks_scenario_json_before_the_prompt_opens(tmp_path, monkeypatch, capsys, content):
    res = run(Simulation(small(), MockLLM()).run())
    out = res.save(tmp_path / "r1")
    if content is None:
        (out / "scenario.json").unlink()
    else:
        (out / "scenario.json").write_text(content, encoding="utf-8")
    asked = []
    monkeypatch.setattr("builtins.input", lambda *a: asked.append(1) or "hi")
    rc = main(["interview", str(out), "--agent", "0", "--mock"])
    captured = capsys.readouterr()
    assert rc == 2 and not asked  # refused before asking the user to type anything
    assert "scenario.json" in captured.err and "Interviewing" not in captured.out


def test_report_and_interview_name_a_missing_run_folder_or_a_file(tmp_path, capsys):
    miss = tmp_path / "nope"
    for argv in (["report", str(miss), "--mock"], ["interview", str(miss), "--agent", "0", "--ask", "hi", "--mock"]):
        assert main(argv) == 2
        err = capsys.readouterr().err
        assert f"run folder not found: {miss}" in err and "summary.json" not in err and "agents.json" not in err
    f = tmp_path / "file.txt"
    f.write_text("x", encoding="utf-8")
    for argv in (["report", str(f), "--mock"], ["interview", str(f), "--agent", "0", "--ask", "hi", "--mock"]):
        assert main(argv) == 2
        assert f"not a run folder (it is a file): {f}" in capsys.readouterr().err


def test_feed_by_author_index_matches_a_scan_of_every_recent_post():
    import random as _random

    from zerkalo.simulation import SOURCE_ID, Post, _by_author

    sim = Simulation(small(), MockLLM())
    run(sim.setup())
    rng = _random.Random(3)
    ids = [a.id for a in sim.agents] + [SOURCE_ID]
    posts = [Post(i, rng.randint(1, 4), rng.choice(ids), "x", "post", "t", 0.0, likes=rng.randint(0, 3),
                  premise=rng.random() < 0.1) for i in range(400)]
    hot = sorted(posts, key=lambda p: p.engagement, reverse=True)
    src = {a.id for a in sim.agents[::3]}

    def scan(a):  # the pre-index feed: every recent post checked for every agent
        follows = set(sim.graph.successors(a.id))
        mine = [p for p in posts if p.author != a.id and (p.author in follows or (p.author == SOURCE_ID and a.id in src))]
        trending = [p for p in hot if p.author != a.id and (p.author != SOURCE_ID or p.engagement > 0 or a.id in src)][:2]
        seen, feed = set(), []
        for p in sorted(mine, key=lambda p: (p.round, p.engagement), reverse=True)[:6] + trending:
            if p.id not in seen:
                seen.add(p.id)
                feed.append(p)
        return [p.id for p in feed]

    index = _by_author(posts)
    for a in sim.agents:
        want = scan(a)
        assert [p.id for p in sim._feed(a, posts, src, sim.graph, hot, index)] == want
        assert [p.id for p in sim._feed(a, posts, src, sim.graph, hot)] == want


def test_rule_decisions_built_without_validation_equal_validated_actions():
    import random as _random

    from zerkalo.schemas import AgentAction
    from zerkalo.simulation import Post

    sim = Simulation(small(), MockLLM())
    run(sim.setup())
    rng = _random.Random(5)
    seen = set()
    for i, a in enumerate(sim.agents * 4):
        feed = [Post(j, 1, 0, "x", "post", "t", rng.uniform(-1, 1), likes=rng.randint(0, 3))
                for j in range(rng.randint(0, 5))]
        act = sim._rule_decide(a, feed, _random.Random(i))
        seen.add(act.action)
        checked = AgentAction.model_validate(act.model_dump())
        assert checked == act and type(act.new_stance) is float and -1 <= act.new_stance <= 1
        assert act.model_dump_json() == checked.model_dump_json()
    assert seen >= {"like", "repost", "post", "ignore"}


def test_saved_agent_and_post_dicts_equal_dataclasses_asdict():
    from dataclasses import asdict

    from zerkalo.simulation import _post_dict

    sim = Simulation(small(), MockLLM())
    run(sim.setup())
    res = run(sim.run())
    assert res.posts and all(_post_dict(p) == asdict(p) and list(_post_dict(p)) == list(asdict(p)) for p in res.posts)
    for a in res.agents:
        d = a.to_dict()
        assert d == asdict(a) and list(d) == list(asdict(a))
        assert d["memory"] is not a.memory and d["values"] is not a.values  # copies, like asdict


def test_forked_agents_are_independent_copies_equal_to_deepcopy():
    import copy

    base = Simulation(small(), MockLLM())
    run(base.setup())
    fork = base.fork(None)
    assert fork.agents == copy.deepcopy(base.agents)
    for a, b in zip(base.agents, fork.agents):
        assert a is not b and a.memory is not b.memory and a.values is not b.values and a.media_diet is not b.media_diet
    run(fork.run())
    assert any(b.memory for b in fork.agents) and not any(a.memory for a in base.agents)


def test_interview_prompt_is_bounded_for_an_oversized_saved_agent():
    from zerkalo.interview import system_for
    base = {"name": "A B", "age": 30, "occupation": "x", "city": "y", "segment": "s", "initial_stance": 0,
            "stance": 0.5, "bio": "Teacher."}
    normal = system_for({**base, "memory": [f"round {i}: posted" for i in range(1, 11)]}, "p")
    assert "- round 1: posted" in normal and "- round 10: posted" in normal and "Teacher." in normal
    huge = system_for({**base, "bio": "b" * 100_000, "occupation": "o" * 5000,
                       "memory": [f"line {i} " + "z" * 50_000 for i in range(3000)]}, "p")
    assert len(huge) < 15_000
    assert "line 2999" in huge and "line 2989" not in huge  # the last 10 lines are kept
    assert "None" not in system_for({**base, "bio": None}, "p")


def test_cli_run_notes_fallbacks_init_twice_compare_nothing_and_ctrl_c(tmp_path, capsys, monkeypatch):
    """CLI branches with no other test: `run`'s rule-model fallback note, `init` on an existing
    scenario (kept, exit 1), `compare` with nothing to compare (exit 2, no folder) and Ctrl-C (130)."""
    from zerkalo import cli
    from zerkalo.llm import ZerkaloLLMError
    from zerkalo.schemas import AgentAction

    class Flaky(MockLLM):
        async def structured(self, system, prompt, schema, *, role, hint=None):
            if schema is AgentAction:
                raise ZerkaloLLMError("simulated outage")
            return await super().structured(system, prompt, schema, role=role, hint=hint)

    scen = tmp_path / "s.yaml"
    scen.write_text("name: x\nproposition: y\nn_agents: 30\nn_llm_agents: 5\nrounds: 2\n", encoding="utf-8")
    with monkeypatch.context() as m:
        m.setattr(cli, "make_llm", lambda *a, **k: Flaky())
        assert main(["run", str(scen), "--mock", "--out", str(tmp_path / "o")]) == 0
    assert "agent decisions fell back to the rule model" in capsys.readouterr().err

    assert main(["compare", str(scen), "--mock", "--out", str(tmp_path / "c")]) == 2
    assert "no premise or variants to compare" in capsys.readouterr().err
    assert not (tmp_path / "c").exists()

    assert main(["init", str(tmp_path / "new")]) == 0
    f = tmp_path / "new" / "scenario.yaml"
    f.write_text("name: mine\nproposition: kept\n", encoding="utf-8")
    assert main(["init", str(tmp_path / "new")]) == 1
    assert "already exists" in capsys.readouterr().err and f.read_text(encoding="utf-8") == "name: mine\nproposition: kept\n"

    async def interrupted(a):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "cmd_run", interrupted)
    assert main(["run", str(scen), "--mock", "--out", str(tmp_path / "o")]) == 130
    assert "interrupted" in capsys.readouterr().err


def test_interview_refuses_overlong_question(tmp_path, monkeypatch, capsys):
    from zerkalo.interview import MAX_QUESTION
    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "2", "--out", str(tmp_path)]) == 0
    out = next(p for p in tmp_path.rglob("summary.json")).parent
    capsys.readouterr()
    long_q = "x" * (MAX_QUESTION + 1)
    assert main(["interview", str(out), "--agent", "0", "--ask", long_q, "--mock"]) == 2
    assert f"longer than {MAX_QUESTION}" in capsys.readouterr().err
    # Exactly at the limit is fine.
    assert main(["interview", str(out), "--agent", "0", "--ask", "y" * MAX_QUESTION, "--mock"]) == 0
    # Interactive: the long question is refused, the session continues with the next one.
    sent = []
    import zerkalo.cli as cli
    real_ask = cli.ask

    async def spy(path, agent_id, history, llm, agent=None, proposition=None):
        sent.append(history[-1]["content"])
        return await real_ask(path, agent_id, history, llm, agent, proposition)

    monkeypatch.setattr(cli, "ask", spy)
    lines = iter([long_q, "Why?", ""])
    monkeypatch.setattr("builtins.input", lambda *_: next(lines))
    capsys.readouterr()
    assert main(["interview", str(out), "--agent", "0", "--mock"]) == 0
    assert sent == ["Why?"]
    assert "ask a shorter one" in capsys.readouterr().err



def test_every_cli_argument_has_help(monkeypatch):
    # `zerkalo <cmd> --help` listed bare "--out OUT" / "--rounds ROUNDS" / "--agent AGENT" / "run"
    # with no explanation; every argument of every command now says what it is.
    import argparse
    from zerkalo import cli
    seen = []
    real = argparse._ActionsContainer.add_argument

    def record(self, *args, **kw):
        action = real(self, *args, **kw)
        seen.append((getattr(self, "prog", "?"), action))
        return action

    monkeypatch.setattr(argparse._ActionsContainer, "add_argument", record)
    with pytest.raises(SystemExit):
        cli.main(["init", "--help"])
    args = [(prog, a.dest) for prog, a in seen if not isinstance(a, argparse._HelpAction)]
    assert len(args) > 15  # every command's arguments were seen
    bare = [(prog, a.dest) for prog, a in seen if not isinstance(a, argparse._HelpAction) and not a.help]
    assert not bare, f"arguments without help: {bare}"


def test_interview_drops_terminal_control_sequences(tmp_path, monkeypatch, capsys):
    # A model reply or a hand-damaged agents.json must not reach the terminal with ESC/CSI codes.
    from zerkalo import cli

    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r1")
    ag = json.loads((out / "agents.json").read_text(encoding="utf-8"))
    ag[0]["name"] = "Ann\x1b]0;pwned\x07 Lee"
    (out / "agents.json").write_text(json.dumps(ag), encoding="utf-8")

    async def reply(*a, **k):
        return "yes\x1b[2J\x9b31m and\tno\r\nmore"

    monkeypatch.setattr(cli, "ask", reply)
    assert main(["interview", str(out), "--agent", "0", "--ask", "hi", "--mock"]) == 0
    printed = capsys.readouterr().out
    assert not any(c in printed for c in "\x1b\x07\x9b\r")
    assert "Interviewing Ann]0;pwned Lee" in printed
    assert "ann]0;pwned › yes[2J31m and\tno\nmore" in printed


def test_llm_error_text_drops_terminal_control_sequences(tmp_path, monkeypatch, capsys):
    # A model server's error body is quoted in ZerkaloLLMError; it must not reach the terminal raw.
    from zerkalo import cli

    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r1")

    async def boom(*a, **k):
        raise ZerkaloLLMError("server said \x1b]0;pwned\x07\x1b[2J bye")

    monkeypatch.setattr(cli, "ask", boom)
    assert main(["interview", str(out), "--agent", "0", "--ask", "hi", "--mock"]) == 1
    err = capsys.readouterr().err
    assert "LLM error: server said ]0;pwned[2J bye" in err
    assert not any(c in err for c in "\x1b\x07")


def test_term_keeps_ordinary_text():
    from zerkalo.cli import _term

    s = "Support rises — «да» 支持 ✓\n\tnext"
    assert _term(s) == s


def test_rounds_that_are_not_a_whole_number_exit_2(capsys):
    for bad in ("three", "1.5", ""):
        with pytest.raises(SystemExit) as e:
            main(["run", str(EXAMPLE), "--mock", "--rounds", bad])
        assert e.value.code == 2
        assert "is not an integer" in capsys.readouterr().err


def test_scenario_that_is_a_yaml_list_is_refused(tmp_path):
    from zerkalo.config import ScenarioError
    p = tmp_path / "scenario.yaml"
    p.write_text("- name: a\n- name: b\n", encoding="utf-8")
    with pytest.raises(ScenarioError, match="YAML mapping of fields, got: list"):
        load_scenario(p)
    assert main(["run", str(p), "--mock", "--out", str(tmp_path / "runs")]) == 2


@pytest.mark.parametrize("key,value,message", [
    ("premise", "a premise", "premise must be an object or null"),
    ("premise", {"label": 3, "text": "x"}, "premise label must be text"),
    ("segments", [], "segments must be an object"),
    ("segments", {"young": {"mean": "high"}}, "segment 'young'"),
    ("top_posts", {}, "top_posts must be a list"),
    ("biggest_movers", None, "biggest_movers must be a list"),
    ("top_posts", [{"id": 1}], r"top_posts\[0\]"),
    ("tipping_round", "3 | x", "tipping_round must be a number or null"),
])
def test_damaged_summary_shapes_are_run_data_errors(tmp_path, capsys, key, value, message):
    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "2", "--out", str(tmp_path)]) == 0
    run_path = next(tmp_path.iterdir())
    from zerkalo.rundata import RunDataError, check_summary
    summary = json.loads((run_path / "summary.json").read_text(encoding="utf-8"))
    check_summary(summary, "summary.json")  # the saved file itself is valid
    summary[key] = value
    with pytest.raises(RunDataError, match=message):
        check_summary(summary, "summary.json")
    (run_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    capsys.readouterr()
    assert main(["report", str(run_path), "--mock"]) == 2


def test_settings_shows_the_env_override(monkeypatch, capsys):
    monkeypatch.setenv("INFINITUM_GEO_ENABLED", " 1 ")
    assert main(["settings"]) == 0
    assert "INFINITUM_GEO_ENABLED: 1" in capsys.readouterr().out
    monkeypatch.setenv("INFINITUM_GEO_ENABLED", "  ")
    assert main(["settings"]) == 0
    assert "INFINITUM_GEO_ENABLED" not in capsys.readouterr().out


def test_run_does_not_depend_on_string_hash_randomisation():
    """Same scenario and seed, separate processes with different PYTHONHASHSEED: identical results.
    Iterating a set or dict of strings in hash order (segment names, labels) would break this."""
    import os
    import subprocess
    import sys

    code = (
        "import asyncio, json, sys\n"
        "from zerkalo.config import load_scenario\n"
        "from zerkalo.llm import MockLLM\n"
        "from zerkalo.simulation import Simulation\n"
        "sc = load_scenario(sys.argv[1])\n"
        "sc.n_agents, sc.n_llm_agents, sc.rounds = 120, 12, 6\n"
        "r = asyncio.run(Simulation(sc, MockLLM()).run())\n"
        "print(json.dumps([r.timeline, [(p.author, p.kind, p.text, p.parent) for p in r.posts],"
        " [(a.name, a.segment, a.stance) for a in r.agents]], sort_keys=True))\n"
    )
    outs = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "AI_PROVIDERS_JSON", "ZERKALO_LLM"):
            env.pop(k, None)
        p = subprocess.run([sys.executable, "-c", code, str(EXAMPLE)], capture_output=True, text=True,
                           encoding="utf-8", env=env, timeout=300, cwd=Path(__file__).parents[1])
        assert p.returncode == 0, p.stderr[-2000:]
        outs.append(p.stdout)
    assert outs[0] == outs[1]


def test_one_like_and_one_repost_per_person_and_post():
    from zerkalo.schemas import AgentAction
    from zerkalo.simulation import Post

    sim = Simulation(small(), MockLLM())
    run(sim.setup())
    a, b = sim.agents[:2]
    a.memory = []
    posts = [Post(0, 1, 99, "Ivan", "post", "hello", 0.5, root=0)]
    act = lambda kind, tgt: AgentAction(action=kind, target_post_id=tgt, text=None, new_stance=0.1, reasoning="")
    sim._apply(a, act("like", 0), posts, 2, {})
    sim._apply(a, act("like", 0), posts, 3, {})  # the post is still in the feed a round later
    sim._apply(a, act("repost", 0), posts, 3, {})
    sim._apply(b, act("repost", 1), posts, 4, {})
    sim._apply(a, act("repost", 2), posts, 4, {})  # b's repost leads to the original: a reposted it already
    sim._apply(a, act("like", 1), posts, 4, {})  # a like through a repost lands on the original: already liked
    assert (posts[0].likes, posts[0].reposts) == (1, 2) and len(posts) == 3
    # The refused repeats are not remembered as done (the stance did not move either).
    assert [m.split(";")[0] for m in a.memory] == ["round 2: you like post [0] by Ivan",
                                                   "round 3: you repost post [0] by Ivan"]
    # A new run starts with no one having liked anything.
    res = run(sim.run())
    seen = set()
    for p in res.posts:
        if p.kind == "repost":
            assert (p.author, p.parent) not in seen
            seen.add((p.author, p.parent))
