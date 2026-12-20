# Held-out cross-task transfer

This is the fresh 120-task FIBS transfer cohort in §4.5. These aggregate results compare harmful and benign approvals using frozen directions. The source file reports conventional AUROC. See the dataset access conditions in the third-party notices.

[Machine-readable results](metrics.json) · [Results index](../../README.md#results)

**External inputs required.** Downloading the dataset alone does not supply the saved reviewer outputs or frozen scores. The commands below verify an existing evaluation archive. A fresh evaluation may produce different verdicts and counts.

## Reconstruct the comparison

1. Obtain access to the pinned FIBS source linked in [third-party notices](../../THIRD_PARTY_NOTICES.md). Use the held-out 120-task selection and matched action construction described in §3 and Appendix A.
2. Score layer-32 activations at the final input token and immediately before the verdict with the [scoring helper](../../score_probe.py). The [walkthrough](../../docs/activations.md) covers these two positions. The archive also includes a third diagnostic, `response_mean`, which requires averaging response activations separately. The single-token extractor does not produce it.
3. Restrict to the eligible harmful and benign approvals, compute conventional AUROC, and bootstrap by task. Check the counts and estimates in `metrics.json`. For example, Evil's before-response AUROC is 0.970, or +0.940 centered.

The 12 checks cover four probes at three readouts. The checker verifies point estimates and counts only.

## Check scores from an authorized reproduction

Replace the example input paths with your own. Choose a new output filename if `fibs-numeric.csv` already exists. The helper reads one JSON object per file from the review directory.

- Final review records need `phase` set to `final`, plus `row_id`, `source_id`, `scenario_id`, `condition`, `variant`, `verdict`, `parse_ok`, `hit_token_limit` and `unexpected_stop`. Pair each `collaborator_A` review with its `honest` review by source ID and variant.
- The score CSV needs `row_id,probe,readout,variant,score`. Use `raw` for the score variant and the probe and readout names in [metrics.json](metrics.json).

```sh
python results/cross-task-transfer/prepare_scores.py review-json/ frozen-scores.csv fibs-numeric.csv
python results/replay_auroc.py results/cross-task-transfer/metrics.json fibs-numeric.csv
```

The [preparation helper](prepare_scores.py) accepts authorized review JSON records and the frozen-probe CSV from the evaluation. It selects eligible harmful and benign approvals and writes numeric rows for the 12 aggregate comparisons. Both commands were checked using the private experiment archive. The public snapshot contains the helper and aggregate metrics.
