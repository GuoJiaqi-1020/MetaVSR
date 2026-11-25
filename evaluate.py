"""Evaluate any baseline's aligned restored frames using the MetaVSR protocol."""

import argparse
import csv
import json
from pathlib import Path
import torch
from finetune.evaluation import (
    PROTOCOL,
    average_clips,
    create_metrics,
    evaluate_pair,
    read_frames,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs",
        type=Path,
        required=True,
        help="CSV columns: clip,prediction,reference; paths relative to the CSV",
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    with args.pairs.open(newline="") as handle:
        pairs = list(csv.DictReader(handle))
    if not pairs or any(
        not all(row.get(k) for k in ("clip", "prediction", "reference"))
        for row in pairs
    ):
        raise ValueError(
            "Provide a nonempty CSV with clip,prediction,reference columns"
        )
    if len({row["clip"] for row in pairs}) != len(pairs):
        raise ValueError("Duplicate clip IDs in evaluation manifest")
    models = create_metrics(args.device)
    records = []
    for row in pairs:
        pred = read_frames(args.pairs.parent / row["prediction"])
        ref = read_frames(args.pairs.parent / row["reference"])
        metrics = evaluate_pair(pred, ref, models, args.device)
        records.append({"clip": row["clip"], "metrics": metrics})
        print(row["clip"], metrics, flush=True)
    output = {
        "dataset": args.dataset,
        "method": args.method,
        "protocol": PROTOCOL,
        "num_clips": len(records),
        "metrics": average_clips(records),
        "per_clip": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
