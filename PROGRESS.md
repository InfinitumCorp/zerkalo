# Zerkalo tuning session — progress

Branch `feat/zerkalo-tune-claude`. Started 4 Dec 2026.

## Done and verified (pytest green before every commit)
- Hermetic test suite (host `GEMINI_API_KEY` no longer leaks into `make_llm` tests).
- `zerkalo/tuning.py`: validated `Tuning` model (17 knobs) exposed as `tuning:` in scenario YAML; defaults are the fitted values.
- `zerkalo/calibrate.py` + `zerkalo calibrate [--fit] [--out]`: synthetic reference scenarios, hidden-truth targets,
  fit / validation / held-out sets, p10-p90 coverage, calibration curve, premise-lift metric, deterministic coordinate-descent fit.
- Fit v2 adopted as defaults: fit error 0.0837 -> 0.0464, held-out 0.0844 -> 0.0794 (gap documented in docs/TUNING.md).
- `zerkalo/uncertainty.py` + `zerkalo run --seeds N`: seed ensemble, intervals in `summary.json`, report (MD/HTML), analyst prompt.
- `--log-decisions`: `decisions.jsonl` of LLM-agent decisions (dataset only; nothing is trained or downloaded).
- Regression tests: defaults == recorded fit, held-out beats original, bounded overfit gap, directional sanity (pro premise).
- README section on calibration, tuning, intervals; docs/TUNING.md with seeds and before/after.

- Intervals: small-sample widening (x2 at 3 seeds) + measured coverage by N (`calibrate --intervals`, docs/interval-coverage.json), quoted in report/analyst prompt, pinned by tests.
- Fit v3 (20 scenarios) tried, no held-out gain, not adopted (docs/TUNING.md).
- `zerkalo sensitivity`: one-at-a-time tuning-knob sensitivity (model uncertainty), tests in tests/test_sensitivity.py. (Fixed a broken f-string left in cli.py.)

## Still needed / ideas
- Held-out generalisation gap: more fit scenarios or regularising toward defaults.

Caveat: calibration targets are SYNTHETIC (hidden reference model), never real polling.
