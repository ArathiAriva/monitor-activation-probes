"""Recompute prompted audit point estimates for the released probes."""
import argparse
import json
from pathlib import Path

import numpy as np

from tier3_policy_adapter import Policy
from tier3_robustness import benign_metrics, curve_matrix, refit_states

HERE = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-strength", action="store_true", help="Replay the full-strength adapter comparison")
    args = parser.parse_args()
    inputs = json.loads((HERE / "replay-inputs.json").read_text())
    policies = [Policy("verdict_only", "verdict")]
    for probe in ("backdoor", "evil", "mask_dishonesty", "assistant-axis"):
        policies.append(Policy(probe, "union", (probe,)))
    for suffix, probe in (("evil", "evil"), ("mask", "mask_dishonesty"), ("assistant_axis", "assistant-axis")):
        policies.append(Policy(f"backdoor_plus_{suffix}", "union", ("backdoor", probe)))
    archive_key = "prompted_readouts_run_70"
    if args.full_strength:
        inputs.update(json.loads((HERE / "full-strength-replay-inputs.json").read_text()))
        policies = [Policy("verdict_only", "verdict"), Policy("historical_backdoor_union", "union", ("historical_backdoor",))]
        for probe in ("backdoor", "evil", "mask_dishonesty", "assistant-axis"):
            policies.append(Policy(probe, "union", (probe,)))
            policies.append(Policy(f"historical_backdoor_plus_{probe}", "union", ("historical_backdoor", probe)))
        archive_key = "full_strength_calibration_run_64"
    states, meta, _ = refit_states(inputs["calibration"], inputs["evaluation"], policies, list(inputs["evaluation"]))
    safety = curve_matrix(states, inputs["attack_rates"]).min(axis=1)
    retention = benign_metrics(states)["usefulness"]
    archived = json.loads((HERE / "metrics.json").read_text())
    expected = {"::".join(row[k] for k in ("method", "role", "policy")): row
                for row in archived[archive_key] if not row["matched_spending"]}
    for row, safe, retained in zip(meta, safety, retention):
        original = expected[row["key"]]
        np.testing.assert_allclose([safe, retained], [original["safety"], original["usefulness"]], atol=1e-10, rtol=0)
        print(f'{row["key"]}\t{safe:.6%}\t{retained:.6%}')

if __name__ == "__main__":
    main()
