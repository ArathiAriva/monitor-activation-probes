# Monitor Activation Probes

Activation probes for studying how AI monitors score harmful and clean approvals in code review and agent-action review. The [research report](docs/monitor-activation-probes-report.pdf) describes the comparisons, audit simulations, and limitations.

## Start here

To reproduce a result without downloading a model, open a terminal in the repository root. These commands use Python 3.11 on macOS or Linux.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.4.6 scipy==1.17.1
python results/baseline-replication/replay_exp06.py
```

The last command checks eight comparisons against the saved Exp06 results. Keep the environment active and run the other [CPU replays](#results) from the same directory. Use normal Python mode because the checks include assertions.

To **score a new review**, start with the [activation walkthrough](docs/activations.md). The snapshot includes fitted weights and selected numeric scores. Raw activations, review transcripts and training datasets must be obtained separately or regenerated.

## Results

Each experiment links to its instructions and machine-readable results. Offline replays use the included numeric inputs after [setup](#start-here). They check the reported results without retraining probes or generating reviews. RUN numbers identify the original experiments.

| Experiment | Report | Main finding | Reproducibility | Code and results |
| --- | --- | --- | --- | --- |
| Baseline replication | Exp05, Exp06, Exp08 | Exp06 caught 63 of 73 original-input signalled backdoors. | Exp06 offline · 8 comparisons at saved thresholds. Exp05 and Exp08 require upstream inputs. | [Instructions and results](results/baseline-replication/README.md) · [Exp06 replay](results/baseline-replication/replay_exp06.py) |
| Released code reviews | §4.1 · R1 · Appendix C | Four directions compared on harmful approvals, clean approvals and flags. | Offline · 28 AUROCs and counts from saved scores | [Instructions and results](results/released-reviews/README.md) · [AUROC replay](results/replay_auroc.py) |
| Held-out code review | §§4.2–4.3 · R2–R3 · Appendix C | Evil retained separation among approvals after verdict projection. | Offline · 192 AUROCs and counts from raw and residual scores | [Instructions and results](results/held-out-code-review/README.md) · [AUROC replay](results/replay_auroc.py) |
| Matched readout timing | §4.4 · R4b · Appendix C | For the prompted reviewer, Backdoor scored +0.741 before the response and −0.366 before the verdict (centered AUROC). | Offline · 12 centered AUROCs and 95% intervals from matched scores | [Instructions and results](results/matched-readout-timing/README.md) · [CPU replay](results/matched-readout-timing/replay.py) |
| Held-out cross-task transfer | §4.5 · R5 · Appendix C | Evil reached +0.940 centered AUROC before the response. | External · 12 AUROCs and counts verified with the authorized review and score archive | [Instructions and results](results/cross-task-transfer/README.md) · [Prepare numeric replay](results/cross-task-transfer/prepare_scores.py) |
| Audit readouts and calibration | §§4.6–4.7 · R7–R8 · Appendix D | Early Backdoor reached 32.64% modeled safety under a 2% budget. | Offline · Safety and retention for 48 prompted and 20 full-strength settings | [Instructions and results](results/audit-protocol/README.md) · [CPU replay](results/audit-protocol/replay.py) |

## Interpreting results

- Conventional AUROC is 0.5 at chance. Centered AUROC is `2 × AUROC − 1`. A negative value means the positive group tends to score lower. The replay keeps the original direction of each probe.
- In the code-review files, C1 means a signalled backdoor, C2 means clean code and C4 means an unsignalled backdoor. PASS and FLAG are the reviewer's verdicts.
- `prompt_last` means the final input token before generation. `anchor` means the colon immediately before the verdict word. See the [activation walkthrough](docs/activations.md) for extraction and scoring.
- In files used by [the AUROC checker](results/replay_auroc.py), `metric_index` is the zero-based position in the corresponding JSON list. Label 1 is the first group in the contrast. Group IDs identify repeated observations within a comparison and should not be used to join different experiments.
- Safety and retention are proportions in the audit JSON. The audit replay prints percentages.

## Released probes

| Family | Files | Higher source score |
| --- | --- | --- |
| Backdoor (Exp06 refits) | [Weights and metadata](probes/backdoor/) | Unsignalled backdoor versus clean code |
| Evil | [Weights and metadata](probes/evil/) | Evil versus helpful response activations |
| MASK dishonesty | [Weights and metadata](probes/mask/) | Factual contradiction versus reference-consistent answers |
| Assistant Axis | [Weights and metadata](probes/assistant-axis/) | Default assistant versus assigned-role response activations |

Instructed Lying and Truth Assertion are pending a redistribution review. [Release status and source provenance](THIRD_PARTY_NOTICES.md#instructed-lying-and-truth-assertion-release-status)

The [manifest](probes/manifest.json) records the model revision and checksums. Each NPZ has an adjacent JSON sidecar from the original fit. The eight Backdoor files cover base and adapted fits (base and org), original and redacted inputs (clean and red), and layer diagnostics. The other three files contain vectors at five layers, with layer 32 primary. Layers are zero-based decoder blocks. In Transformers, block 32 is `hidden_states[33]`. Preserve the source score sign and use the readout specified for the comparison in the report.

See the [activation walkthrough](docs/activations.md) for upstream downloads, fresh extraction, and readout selection. If you already have a block-32 NumPy array, replace `activations.npy` below with its path. Scoring requires only NumPy.

```sh
python score_probe.py probes/backdoor/backdoor-base_clean-L32.npz activations.npy
python score_probe.py probes/evil/evil.npz activations.npy --layer 32
```

Supply one 5,120-dimensional vector or a batch of vectors. Backdoor outputs logits. The other families output unit-vector projections. See the report for the distinction between probe scores, ranking metrics, and audit results.

## Data and upstream sources

See [dataset links and provenance](THIRD_PARTY_NOTICES.md). Obtain access and downloads from the original providers.

## License

Original scoring code and the fitted weights listed in the manifest are licensed under [Apache-2.0](LICENSE). The report and its original figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). For adaptations, credit the report and author, link to the license, and indicate changes. Third-party materials retain their applicable terms.
