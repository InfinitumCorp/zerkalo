"""Directional sanity: a pro premise must not lower support vs the no-premise baseline (any seed)."""
import asyncio
from pathlib import Path

import pytest

from zerkalo.compare import compare
from zerkalo.config import load_scenario
from zerkalo.llm import MockLLM

EXAMPLE = Path(__file__).parents[1] / "examples" / "weekend-pedestrian" / "scenario.yaml"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_pro_premise_does_not_lower_support(tmp_path, seed):
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds, sc.random_seed = 150, 12, 8, seed
    res = asyncio.run(compare(sc, MockLLM(seed=seed), tmp_path))
    by = {(r.premise.label if r.premise else "baseline"): r.summary() for r in res}
    base = by["baseline"]["final_support"]
    for label in ("A", "B", "C"):
        assert by[label]["final_support"] >= base - 0.02, (label, by[label]["final_support"], base)
        assert by[label]["exposure"] > by["baseline"]["exposure"]
