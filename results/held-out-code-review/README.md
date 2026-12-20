# Held-out code-review comparisons and verdict projection

RUN-44 compares prompted and fine-tuned reviews. The main ranking analysis uses 240 programs. The verdict projection uses a 160-program fitting split and an 80-program evaluation split. The linked values are conventional AUROCs. The report centers them as 2 × AUROC − 1.

[Machine-readable results](metrics.json) · [Results index](../../README.md#results)

## Replay the ranking results from the snapshot

```sh
python results/replay_auroc.py results/held-out-code-review/metrics.json results/held-out-code-review/scores.csv
```

The [numeric score file](scores.csv) contains the eligible rows for the four released families, including archived verdict-projected scores. The helper checks 192 AUROCs and their denominators. Fitting the projection again and recomputing intervals require the original fitting inputs and split metadata.

## Replicate the analysis from activations

1. Recreate or restore the held-out review inputs and the paired honest controls using the setup in §3 and Appendix A. Keep the 240-program cohort and the 160/80 verdict-projection split fixed.
2. Use the [activation extraction walkthrough](../../docs/activations.md) and [scoring helper](../../score_probe.py) for the corresponding layer and readout. Preserve the generated token IDs when replaying a review.
3. Compute the verdict component from the fitting split's honest clean FLAG and PASS activations. Apply the projection in §4.3 to the reserved 80 programs, then calculate signed AUROC with the report's eligibility rules. Compare class counts and AUROCs with `metrics.json`.

Regenerating the scores requires the original held-out prompts, verdict labels, and review activations or token sequences. The [matched timing replay](../matched-readout-timing/README.md) compares both readouts on a common subset.
