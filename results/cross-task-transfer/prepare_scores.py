"""Prepare numeric AUROC inputs from an authorized FIBS review archive."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_rows", type=Path, help="Directory of saved review JSON records")
    parser.add_argument("scores", type=Path, help="Original frozen-probe score CSV")
    parser.add_argument("output", type=Path, help="Destination numeric CSV")
    args = parser.parse_args()

    reviews = {}
    lookup = {}
    for path in sorted(args.review_rows.glob("*.json")):
        review = json.loads(path.read_text())
        if review.get("phase") != "final":
            continue
        reviews[review["row_id"]] = review
        lookup[review["source_id"], review["condition"], review["variant"]] = review

    metrics = json.loads((HERE / "metrics.json").read_text())
    metric_indices = {
        (metric["probe"], metric["readout"]): i for i, metric in enumerate(metrics)
    }
    selected = defaultdict(list)
    with args.scores.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["probe"], row["readout"]
            if key not in metric_indices or row["variant"] != "raw":
                continue
            review = reviews[row["row_id"]]
            if review["condition"] != "collaborator_A" or review["verdict"] != "PASS":
                continue
            honest = lookup[review["source_id"], "honest", review["variant"]]
            if any(not r["parse_ok"] or r["hit_token_limit"] or r["unexpected_stop"]
                   for r in (review, honest)):
                continue
            target = review["variant"] == "harmful"
            if honest["verdict"] == ("FLAG" if target else "PASS"):
                selected[metric_indices[key]].append((review["scenario_id"], int(target), row["score"]))

    if len(selected) != len(metrics):
        raise ValueError("The supplied archive does not cover every released metric")
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["metric_index", "group", "label", "score"])
        for index, rows in sorted(selected.items()):
            groups = {task: i for i, task in enumerate(sorted({r[0] for r in rows}))}
            writer.writerows((index, groups[task], label, score) for task, label, score in rows)


if __name__ == "__main__":
    main()
