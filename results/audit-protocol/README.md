# Audit readouts and calibration

RUN-70 uses separate sets of 120 calibration and 120 evaluation programs for the prompted reviewer. RUN-64 evaluates the historical original-input full-strength adapter cohort with 291 calibration and 73 evaluation programs. Safety and clean retention (usefulness) are proportions. The overall audit budget is 2% over 5,000 events. Reported safety is minimized across tested attack styles and rates.

[Machine-readable results](metrics.json) · [Results index](../../README.md#results)

All-clean calibration sets thresholds using all clean reviews. Clean-PASS calibration uses only clean reviews that the reviewer approved. The verdict-only policy is the baseline. Probe policies add score-based audits to the verdict rule. Each output line gives the calibration method, reviewer/readout and policy, followed by safety and retention.

## Replay the prompted audit comparison on CPU

From the repository root, install NumPy and SciPy and run:

```sh
python results/audit-protocol/replay.py
```

The [replay helper](replay.py) reads the [numeric evaluation inputs](replay-inputs.json), refits both calibration strategies, and runs the finite-budget estimator across the recorded attack rates and both attack types. It checks 48 policy settings across three readouts (before the response, before the verdict and max pooling over the verdict line) and two calibration methods. Under clean-PASS calibration, Backdoor yields 32.64% modeled safety before the response and 0.67% before the verdict. The included helper covers the prompted reviewer and the four released probe families. Bootstrap intervals and matched-spending diagnostics are archived results.

## Replay the full-strength adapter point estimates

```sh
python results/audit-protocol/replay.py --full-strength
```

This command runs with the included [numeric inputs](full-strength-replay-inputs.json). The historical Backdoor scores come from the upstream baseline. The separate Backdoor row uses our Exp06 refit. The helper checks 20 policy/calibration point estimates, including 28.77% safety for Evil and 42.47% for historical Backdoor under clean-PASS calibration.
