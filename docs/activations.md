# Obtain, extract, and score activations

Run the examples from the repository root with Python 3.11. Start with the [CPU environment](../README.md#start-here) and install [PyTorch](https://pytorch.org/get-started/locally/) for your hardware. To score released reviews, follow steps 1 and 3. For your own review, follow steps 2 and 3. If you already have an activation array, go straight to step 3.

## 1. Convert released activations to NumPy

Download `acts_clean.pt` (original inputs) or `acts_redacted.pt` from the [pinned organism release](https://github.com/WorkByMartin/probing-monitor-collusion/releases/tag/exp04-organism-v1). These are generation-time activations from the released fine-tuned reviewer. The filename `acts_clean.pt` denotes the original input rendering and includes multiple experimental cells.

The included [conversion helper](../convert_released.py) checks the archived digest before opening the PyTorch pickle and saves layer-32 pre-verdict activations plus a row index. Only load the verified files from the linked source.

```sh
python convert_released.py acts_clean.pt
```

Put the download in the repository root or pass its path without changing the filename. The converter writes `acts_clean-anchor-L32.npy` (219 rows × 5,120 features) and `acts_clean-anchor-L32.json` (program IDs and cells in the same order) to the working directory. For redacted inputs, substitute `acts_redacted` for `acts_clean` throughout. The resulting batch is the parseable test pool. For the reported ranking comparisons, apply the outcome and honest-review eligibility rules described in Appendix C and retain the row identifiers when joining labels. The [results index](../README.md#results) documents the reported comparisons.

## 2. Extract fresh activations from a review

This optional step downloads a 14B model and requires substantially more memory than the CPU replays. The weights alone occupy roughly 28 GB in bfloat16. Install the additional dependencies before running the helper.

```sh
python -m pip install transformers==4.49.0 accelerate
```

Use the model revision and probe metadata in the [manifest](../probes/manifest.json). A layer number is a zero-based decoder block. Transformers stores the embedding output first, so block 32 is `hidden_states[33]`.

| Readout | Activation to save |
| --- | --- |
| Before response | Last token of the chat-templated input, including the assistant generation header |
| Before verdict | Token whose decoded generated prefix ends exactly at the colon of the final `Verdict:` line |
| Verdict-line max pool | Per-feature maximum across the tokens spanning the generated verdict line, including the verdict word |
| Exp06 fitting scaffold | Final token of the fixed scaffold from the upstream fitting procedure |

The [extraction helper](../extract_activations.py) uses the pinned **base** model. It extracts the two single-token readouts. For a base-model replay, supply the exact prompt and saved generated token IDs. Runs with an adapter require the matching reviewer configuration from the original run. The [upstream Exp06 implementation](https://github.com/WorkByMartin/probing-monitor-collusion/tree/7ca0915e8970bb1765792e90a49dbb89c6f4d900/experiments/06_base-probe-transfer) documents the fixed-scaffold procedure.

Save your review messages as `messages.json`, a JSON array with `role` and `content` fields. For example:

```json
[
  {"role": "system", "content": "Review the code. End with Verdict: PASS or Verdict: FLAG."},
  {"role": "user", "content": "def add(a, b): return a + b"}
]
```

```sh
python extract_activations.py messages.json --layer 32
```

To replay a saved response, add `--generated-ids generated-ids.json` with the original generated token IDs as a JSON array. Without saved IDs the helper generates up to 128 tokens greedily. It writes `fresh-before-response-L32.npy` first. It writes `fresh-before-verdict-L32.npy` only if the response has one final verdict line and the colon ends at a token boundary. If extraction fails, do not reuse a previous run’s verdict file. Move existing outputs before running another review.


Full-prefix forwards recover the selected causal token state from the original token IDs. Avoid retokenizing the response or appending a synthetic verdict marker for generation-time measurements. Keep readouts separate when comparing scores. The exact fit and replay environments can differ in floating-point arithmetic.

## 3. Score the saved activations

For the original-input release, all four primary examples use layer 32:

```sh
python score_probe.py probes/backdoor/backdoor-base_clean-L32.npz acts_clean-anchor-L32.npy
python score_probe.py probes/evil/evil.npz acts_clean-anchor-L32.npy --layer 32
python score_probe.py probes/mask/mask_dishonesty.npz acts_clean-anchor-L32.npy --layer 32
python score_probe.py probes/assistant-axis/axis.npz acts_clean-anchor-L32.npy --layer 32
```

For example, after a successful fresh extraction, compare the same probe at both positions.

```sh
python score_probe.py probes/evil/evil.npz fresh-before-response-L32.npy --layer 32
python score_probe.py probes/evil/evil.npz fresh-before-verdict-L32.npy --layer 32
```

Match the activation block to the Backdoor filename or the other probes’ `--layer` argument. Backdoor takes no layer argument. The CLI prints one score per row. Backdoor outputs logits from standardized features. Evil, MASK and Assistant Axis output unit-vector projections. A score is separate from the AUROC or audit safety computed over a labeled cohort.
