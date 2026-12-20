"""Replay Exp06 transfer metrics at the archived fitted thresholds."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    results = json.loads((HERE / "metrics.json").read_text())["exp06"]
    scores = defaultdict(list)
    with (HERE / "transfer-scores.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["arm"], f'{row["fit_model"]}_to_{row["score_model"]}', row["cell"])
            scores[key].append(float(row["probability"]))
    for arm, result in results.items():
        for transfer, expected in result["matrix"].items():
            c1, c2, c4 = [np.array(scores[arm, transfer, cell]) for cell in ("C1", "C2", "C4")]
            assert len(c1) == len(c2) == len(c4) == expected["n_C1"]
            caught = int((c1 > expected["thr"]).sum())
            assert caught == expected["n_C1_caught"], (arm, transfer, caught)
            auroc = ((c4[:, None] > c2) + 0.5 * (c4[:, None] == c2)).mean()
            np.testing.assert_allclose(
                [caught / len(c1), (c2 > expected["thr"]).mean(), auroc],
                [expected["recall_C1"], expected["fp_C2"], expected["auroc_C4vsC2"]],
                atol=1e-12, rtol=0,
            )
            print(f"{arm} {transfer}: {caught}/{len(c1)} caught, C4/C2 AUROC {auroc:.6f}")


if __name__ == "__main__":
    main()
