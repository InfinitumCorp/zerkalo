import asyncio
import json

from zerkalo.cli import main
from zerkalo.llm import MockLLM
from zerkalo.sensitivity import perturbed, sensitivity, to_markdown
from zerkalo.simulation import Simulation
from zerkalo.tuning import Tuning

from test_pipeline import small


def test_perturbed_clamps_and_rounds():
    t = Tuning()
    assert perturbed(t, "learn_rate", 10).learn_rate == 1.0
    assert perturbed(t, "follows", 1.25).follows == 10
    assert isinstance(perturbed(t, "follows", 1.1).follows, int)
    assert perturbed(t, "noise", 0.0).noise == 0.005


def test_sensitivity_ranks_and_is_deterministic():
    def go():
        sim = Simulation(small(), MockLLM())
        asyncio.run(sim.setup())
        return asyncio.run(sensitivity(sim, sim.premise, rel=0.3, n_seeds=2))

    a, b = go(), go()
    assert a == b
    swings = [k["swing"] for k in a["knobs"]]
    assert swings == sorted(swings, reverse=True) and swings[0] > 0
    assert abs(sum(k["share"] for k in a["knobs"]) - 1) < 0.02
    assert 0 <= a["model_uncertainty_halfwidth"] < 1
    assert "| Knob |" in to_markdown(a)


def test_sensitivity_cli(tmp_path):
    from test_pipeline import EXAMPLE

    assert main(["sensitivity", str(EXAMPLE), "--mock", "--rounds", "3", "--seeds", "1", "--out", str(tmp_path)]) == 0
    f = list(tmp_path.rglob("sensitivity.json"))
    assert f and json.loads(f[0].read_text())["knobs"]
