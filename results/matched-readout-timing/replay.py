"""Reproduce Figure R4b from matched numeric scores."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

def main():
    grouped = defaultdict(dict)
    with (HERE / "scores.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = (row["probe"], row["reviewer"], row["readout"], int(row["label"]))
            grouped[key][int(row["program"])] = float(row["score"])
    expected = json.loads((HERE / "metrics.json").read_text())
    programs = sorted({program for group in grouped.values() for program in group})
    assert len(programs) == expected["programs"]
    indices = {program: index for index, program in enumerate(programs)}
    draws = np.random.default_rng(20261201).multinomial(
        len(programs), np.full(len(programs), 1 / len(programs)), size=10000
    )
    for row in expected["centered_auroc"]:
        reviewer = {"prompted": "prompted", "fine-tuned": "adapter"}[row["reviewer"]]
        for position, name in (("prompt_last", "before_response"), ("anchor", "before_verdict")):
            groups = [grouped[row["probe"], reviewer, position, label] for label in (1, 0)]
            assert [len(group) for group in groups] == [expected["harmful_approvals"], expected["clean_approvals"]]
            positive, negative = [np.array(list(group.values())) for group in groups]
            wins = (positive[:, None] > negative) + 0.5 * (positive[:, None] == negative)
            wp, wn = [draws[:, [indices[program] for program in group]] for group in groups]
            denominator = wp.sum(axis=1) * wn.sum(axis=1)
            valid = denominator > 0
            bootstrap = 2 * ((wp[valid] @ wins) * wn[valid]).sum(axis=1) / denominator[valid] - 1
            result = [2 * wins.mean() - 1, *np.quantile(bootstrap, [0.025, 0.975])]
            np.testing.assert_array_equal(np.round(result, 3), row[name])
            print(row["probe"], row["reviewer"], name, *(f"{v:+.3f}" for v in result))

if __name__ == "__main__":
    main()
