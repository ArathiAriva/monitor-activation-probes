"""Check archived AUROC point estimates and denominators against numeric rows."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text())
    groups = defaultdict(list)
    with args.scores.open(newline="") as stream:
        for row in csv.DictReader(stream):
            groups[int(row["metric_index"])].append(row)
    expected_indices = {i for i, row in enumerate(metrics) if row["auroc"] is not None}
    if groups.keys() != expected_indices:
        raise ValueError("Score indices differ from the estimable metrics")
    for index, rows in sorted(groups.items()):
        metric = metrics[index]
        scores = np.array([float(row["score"]) for row in rows])
        labels = np.array([int(row["label"]) for row in rows])
        assert np.isfinite(scores).all() and set(labels) == {0, 1}
        positives, negatives = scores[labels == 1], scores[labels == 0]
        counts = (len(rows), len({row["group"] for row in rows}), len(positives), len(negatives))
        assert counts == tuple(metric[key] for key in ("n", "groups", "positive", "negative")), index
        pair_wins = (positives[:, None] > negatives) + 0.5 * (positives[:, None] == negatives)
        np.testing.assert_allclose(pair_wins.mean(), metric["auroc"], atol=1e-12, rtol=0)
    print(f"Verified {len(groups)} AUROCs and all associated denominators")


if __name__ == "__main__":
    main()
