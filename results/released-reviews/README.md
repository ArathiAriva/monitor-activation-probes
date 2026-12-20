# Released code-review comparisons

Original and redacted released reviews. The score sign follows each source probe. AUROC is conventional (0.5 is chance). Assistant Axis was scored on the released reviews in RUN-73.

[Machine-readable results](metrics.json) · [Results index](../../README.md#results)

## Replay the ranking results from the snapshot

```sh
python results/replay_auroc.py results/released-reviews/metrics.json results/released-reviews/scores.csv
```

The [numeric score file](scores.csv) records the eligible rows with labels and within-comparison pseudonymous program IDs. The helper verifies 28 AUROC point estimates and their denominators. Intervals are archived in the metrics.

## Recompute probe scores from activations

1. Download either activation file from the upstream release and use the [conversion helper](../../convert_released.py). The [activation walkthrough](../../docs/activations.md) includes the download and scoring commands.
2. Score the resulting pre-verdict layer-32 array with [the four released probes](../../score_probe.py). Join the resulting scores to the emitted program and cell index by row order.
3. For the reported AUROCs, use the matching honest-review FLAG gate and the comparison definitions in Appendix C. The converter exports program and cell IDs only. To rebuild the groups from scratch you also need per-program honest verdicts and reviewer outcomes. The numeric replay above already includes eligible rows and does not require this join.
