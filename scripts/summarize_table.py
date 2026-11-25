"""Build the main comparison table from measured metrics.json files."""

import argparse
import csv
import json
import math
from pathlib import Path

CLIP_COUNTS = {
    "UDM10": 10,
    "SPMCS": 30,
    "YouHQ40": 40,
    "RealVSR": 50,
    "MVSR4x": 15,
    "MetaSPS": 49,
}
DATASETS = tuple(CLIP_COUNTS)
METHODS = (
    "RealBasicVSR",
    "Upscale-A-Video",
    "MGLD-VSR",
    "STAR",
    "DOVE-5B",
    "MetaVSR-2B",
)
METRICS = ("psnr", "ssim", "lpips", "dists", "clipiqa")


def collect(paths, allow_partial=False):
    records = {}
    for path in paths:
        record = json.loads(Path(path).read_text())
        key = (record["dataset"], record["method"])
        if key in records:
            raise ValueError(f"Duplicate result for {key}")
        if key[0] not in DATASETS or key[1] not in METHODS:
            raise ValueError(f"Unknown main-table dataset/method: {key}")
        if record.get("protocol") != "pyiqa-default-rgb-input-clip-mean-v1":
            raise ValueError(f"Metric protocol missing or inconsistent in {path}")
        if record.get("num_clips", 0) < 1 or set(record.get("metrics", {})) != set(
            METRICS
        ):
            raise ValueError(f"Incomplete metrics in {path}")
        if not all(math.isfinite(value) for value in record["metrics"].values()):
            raise ValueError(f"Nonfinite metrics in {path}")
        per_clip = record.get("per_clip", [])
        clips = [row["clip"] for row in per_clip]
        if len(clips) != record["num_clips"] or len(set(clips)) != len(clips):
            raise ValueError(
                f"Expected one per-clip entry for each reported clip in {path}"
            )
        if not allow_partial and len(clips) != CLIP_COUNTS[key[0]]:
            raise ValueError(
                f"{key[0]} requires {CLIP_COUNTS[key[0]]} clips for the paper comparison, "
                f"got {len(clips)}. Use --allow-partial for a subset."
            )
        if any("metrics" in row for row in per_clip):
            for row in per_clip:
                values = row.get("metrics")
                if not isinstance(values, dict) or set(values) != set(METRICS):
                    raise ValueError(
                        f"Incomplete per-clip metrics for {row['clip']} in {path}"
                    )
                if not all(math.isfinite(value) for value in values.values()):
                    raise ValueError(
                        f"Nonfinite per-clip metrics for {row['clip']} in {path}"
                    )
            for name in METRICS:
                mean = math.fsum(row["metrics"][name] for row in per_clip) / len(clips)
                # Both evaluators round the equal-weight clip mean to four decimal places.
                if not math.isclose(
                    record["metrics"][name], mean, rel_tol=0, abs_tol=0.00005 + 1e-12
                ):
                    raise ValueError(
                        f"Reported {name} disagrees with the per-clip mean in {path}"
                    )
        records[key] = record
    missing = {(d, m) for d in DATASETS for m in METHODS} - records.keys()
    if missing and not allow_partial:
        raise ValueError(
            f"Missing {len(missing)} dataset/method results; use --allow-partial for an explicitly partial table"
        )
    for dataset in DATASETS:
        counts = {
            record["num_clips"] for (d, _), record in records.items() if d == dataset
        }
        clip_sets = {
            tuple(sorted(row["clip"] for row in record.get("per_clip", [])))
            for (d, _), record in records.items()
            if d == dataset
        }
        if len(counts) > 1 or len(clip_sets) > 1:
            raise ValueError(f"Methods evaluated different clips on {dataset}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        nargs="+",
        type=Path,
        required=True,
        help="JSON files or directories searched recursively",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/main_table"))
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    paths = sorted(
        {
            p
            for root in args.results
            for p in (root.rglob("metrics.json") if root.is_dir() else [root])
        }
    )
    if not paths:
        raise ValueError("No measured result files found")
    records = collect(paths, args.allow_partial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "method", "num_clips", *METRICS])
        for dataset in DATASETS:
            for method in METHODS:
                if (dataset, method) in records:
                    r = records[dataset, method]
                    writer.writerow(
                        [
                            dataset,
                            method,
                            r["num_clips"],
                            *(r["metrics"][m] for m in METRICS),
                        ]
                    )
    lines = [
        "# Measured main-table results",
        "",
        "Partial evaluation." if args.allow_partial else "Complete evaluation.",
        "",
    ]
    for dataset in DATASETS:
        lines += [
            f"## {dataset}",
            "",
            "| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | CLIP-IQA ↑ |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for method in METHODS:
            r = records.get((dataset, method))
            values = [f"{r['metrics'][m]:.4f}" if r else "—" for m in METRICS]
            lines.append("| " + " | ".join([method] + values) + " |")
        lines.append("")
    args.output.with_suffix(".md").write_text("\n".join(lines))
    print(args.output.with_suffix(".md"))


if __name__ == "__main__":
    main()
