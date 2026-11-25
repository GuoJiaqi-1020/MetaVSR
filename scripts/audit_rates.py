"""Count transmitted bytes from actual base-video and metadata bitstreams."""

import argparse
import csv
import json
from pathlib import Path


def audit(manifest):
    manifest = Path(manifest)
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Empty rate manifest")
    output = []
    seen = set()
    for row in rows:
        clip = row["clip"]
        if clip in seen:
            raise ValueError(f"Duplicate clip: {clip}")
        seen.add(clip)

        def bitstream(value):
            if not isinstance(value, str) or not value:
                raise ValueError(f"Missing bitstream path for {clip}")
            path = (manifest.parent / value).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            return path

        original = bitstream(row["original_lq"]).stat().st_size
        video = bitstream(row["compressed_lq"]).stat().st_size
        # JSON list supports independent JBIG2 chunks; every transmitted file is counted.
        metadata_paths = json.loads(row["metadata"])
        if not isinstance(metadata_paths, list) or not metadata_paths:
            raise ValueError(
                f"metadata must be a nonempty JSON list of bitstreams for {clip}"
            )
        metadata_files = [bitstream(value) for value in metadata_paths]
        if len(set(metadata_files)) != len(metadata_files):
            raise ValueError(f"Duplicate metadata bitstream for {clip}")
        metadata = sum(path.stat().st_size for path in metadata_files)
        output.append(
            {
                "clip": clip,
                "original_bytes": original,
                "video_bytes": video,
                "metadata_bytes": metadata,
                "total_bytes": video + metadata,
                "within_original_budget": video + metadata <= original,
            }
        )
    totals = {
        key: sum(row[key] for row in output)
        for key in ("original_bytes", "video_bytes", "metadata_bytes", "total_bytes")
    }
    return {
        "num_clips": len(output),
        "totals": totals,
        "per_clip": output,
        "within_aggregate_budget": totals["total_bytes"] <= totals["original_bytes"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="CSV: clip,original_lq,compressed_lq,metadata (JSON list of paths)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["totals"], indent=2))


if __name__ == "__main__":
    main()
