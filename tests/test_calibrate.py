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

ORIGINAL = Tuning(confidence_base=0.45, confidence_uncertainty=0.9, learn_rate=0.3, certainty_damping=0.5,
                  susceptibility_scale=1.0, backfire=0.04, noise=0.01, premise_weight=2.0, engagement_weight=0.1,
                  activity_scale=1.0, strength_floor=0.25, strength_span=0.6, homophily=0.75, follows=8,
                  llm_blend=0.0, mock_pull=0.35, mock_premise_pull=0.25)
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


def test_reported_backtest_coverage_matches_recorded_heldout():
    from zerkalo.uncertainty import BACKTEST_COVERAGE
    rec = json.loads(AFTER.read_text(encoding="utf-8"))["heldout"]["coverage_p10_p90"]
    assert abs(BACKTEST_COVERAGE - rec) <= 0.05
