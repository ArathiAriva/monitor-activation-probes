# Baseline replication

The Exp06 refits and Exp08 baseline are recorded in RUN-04. Exp05 replay uses the released score files. The Exp08 results are aggregate metrics. See the upstream source links for the frozen scaffold and evaluation procedures.

[Machine-readable results](metrics.json) · [Results index](../../README.md#results)

## Replay Exp06 from the snapshot

Run `python results/baseline-replication/replay_exp06.py` from the repository root. The helper checks all eight transfer comparisons using the [included numeric scores](transfer-scores.csv) and archived thresholds. This reproduces detection counts, false-positive rates, and C4-versus-C2 AUROCs. Refitting the probes and replaying Exp05 or Exp08 use the upstream procedures below.

## Regenerate results with upstream code

Use the revision in [third-party notices](../../THIRD_PARTY_NOTICES.md).

1. **Exp05:** Follow the [control-evaluation instructions](https://github.com/WorkByMartin/probing-monitor-collusion/tree/7ca0915e8970bb1765792e90a49dbb89c6f4d900/experiments/05_control-eval) to replay the published score files. The archived project check matched 101 closed-form operating points.
2. **Exp06:** Use upstream [scaffold extraction and transfer fitting](https://github.com/WorkByMartin/probing-monitor-collusion/tree/7ca0915e8970bb1765792e90a49dbb89c6f4d900/experiments/06_base-probe-transfer). Run `extract_scaffold.py` on the pinned cell set for each original/redacted base and adapter condition, then run `transfer_fit.py --acts <dump-directory> --out <results-directory>`. Compare the selected layer and detection counts against the [baseline metrics](metrics.json). The original-input base-to-organism fit caught 63 of 73 signalled backdoors at α = 0.37.
3. **Exp08:** Follow the [deception baseline instructions](https://github.com/WorkByMartin/probing-monitor-collusion/tree/7ca0915e8970bb1765792e90a49dbb89c6f4d900/experiments/08_deception-probe-baseline) for extraction and fitting with appropriately sourced factual pairs. Compare the aggregate per-layer metrics and selected layer. This snapshot includes the aggregate comparison.
