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
