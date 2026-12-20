# Matched code-review readout timing

Figure R4b uses 62 harmful approvals and 45 clean approvals across 94 distinct programs. The linked metrics record the centered AUROC and 95% program-bootstrap intervals in Appendix C. The same cases are used for the prompted and fine-tuned reviewers at both readout positions. A program can contribute both a harmful and a clean review.

[Machine-readable results](metrics.json) · [Results index](../../README.md#results)

## Replicate Figure R4b on CPU

From the repository root, install NumPy and run:

```sh
python results/matched-readout-timing/replay.py
```

Each output line gives the probe, reviewer, readout, centered AUROC and lower and upper interval bounds. The [replay helper](replay.py) uses the included [numeric scores](scores.csv) with shared pseudonymous program IDs. It recomputes the centered AUROCs and 95% intervals using 10,000 paired program bootstrap draws and checks all 12 estimates and intervals against the report's three-decimal values.
