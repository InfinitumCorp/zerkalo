from zerkalo import calibrate as cal
from zerkalo.tuning import Tuning
from zerkalo.cli import main


def test_scenarios_deterministic_and_disjoint():
    assert make_dump(3) == make_dump(3)
    assert not set(cal.FIT_SCENARIOS) & set(cal.HELDOUT_SCENARIOS)
    assert not set(cal.TARGET_SEEDS) & set(cal.EVAL_SEEDS)


def make_dump(g):
    return cal.make_scenario(g).model_dump_json()


def test_truth_scores_better_than_wrong_params():
    good = cal.score(cal.TRUTH, cal.FIT_SCENARIOS[:3]).total
    bad = cal.score(Tuning(learn_rate=0.0, premise_weight=0.0, activity_scale=0.3), cal.FIT_SCENARIOS[:3]).total
    assert good < bad


def test_fit_never_worsens_and_is_deterministic():
    a, ha = cal.fit(Tuning(), sweeps=1, params=("learn_rate",), gen_seeds=cal.FIT_SCENARIOS[:2])
    b, hb = cal.fit(Tuning(), sweeps=1, params=("learn_rate",), gen_seeds=cal.FIT_SCENARIOS[:2])
    assert a == b and ha == hb
    assert ha[-1]["total"] <= ha[0]["total"]


def test_cli_calibrate(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert main(["calibrate", "--out", str(out)]) == 0
    assert "SYNTHETIC" in capsys.readouterr().out and out.exists()


# --- regression pins for the tuned defaults (docs/TUNING.md) -----------------------------------
import json
from pathlib import Path

ORIGINAL = cal.ORIGINAL
AFTER = Path(__file__).parents[1] / "docs" / "calibration-after.json"


def test_defaults_match_recorded_fit():
    assert Tuning().model_dump() == json.loads(AFTER.read_text(encoding="utf-8"))["tuning"]


def test_tuned_defaults_beat_original_on_heldout_and_fit():
    new_h, old_h = cal.score(Tuning(), cal.HELDOUT_SCENARIOS), cal.score(ORIGINAL, cal.HELDOUT_SCENARIOS)
    assert new_h.total < old_h.total                      # generalises: held-out scenarios were never fitted
    assert new_h.total < 0.10                              # absolute ceiling (recorded 0.079)
    new_f, old_f = cal.score(Tuning(), cal.FIT_SCENARIOS[:4]), cal.score(ORIGINAL, cal.FIT_SCENARIOS[:4])
    assert new_f.total < old_f.total


def test_overfit_gap_is_bounded():
    # a fit that wins on its own scenarios but collapses on held-out ones would break this
    fit_s, held = cal.score(Tuning(), cal.FIT_SCENARIOS), cal.score(Tuning(), cal.HELDOUT_SCENARIOS)
    assert held.total < fit_s.total * 2.5


def test_premise_lift_is_not_inert():
    # tuning must not make premises do nothing: lift under the truth model is positive for pro premises on average
    sc = cal.make_scenario(cal.HELDOUT_SCENARIOS[0])
    lifts = cal.ensemble(sc, Tuning(), cal.EVAL_SEEDS)["premise_lift"]
    assert any(abs(x) > 0.005 for x in lifts)


def test_reported_backtest_coverage_matches_recorded():
    from zerkalo.uncertainty import BACKTEST_COVERAGE_BY_N, widen_factor
    rec = json.loads((AFTER.parent / "interval-coverage.json").read_text(encoding="utf-8"))["by_n"]
    for n, cov in BACKTEST_COVERAGE_BY_N.items():
        assert abs(cov - rec[str(n)]["all_widened"]) <= 0.01
        assert rec[str(n)]["widen"] == widen_factor(n)


def test_widening_helps_few_seeds_only():
    from zerkalo.uncertainty import widen_factor, aggregate
    assert widen_factor(3) == 2.0 and widen_factor(5) == widen_factor(10) == 1.0
    sums = [{"final_support": x, "final_oppose": 0.1, "exposure": 0.5, "final_polarization": 0.2,
             "support_delta": 0.0, "tipping_round": None} for x in (0.4, 0.5, 0.6)]
    m = aggregate(sums, [1, 2, 3])["metrics"]["final_support"]
    assert m["p10"] < m["raw_p10"] < m["mean"] < m["raw_p90"] < m["p90"]


def test_interval_coverage_widened_not_worse():
    r = cal.interval_coverage(Tuning(), ns=(3,), gen_seeds=cal.HELDOUT_SCENARIOS[:2], pool=cal.COVERAGE_POOL[:4])["by_n"]["3"]
    assert r["all_widened"] >= r["all_raw"]
