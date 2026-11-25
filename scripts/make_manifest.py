"""Write a deterministic, relative-path manifest for training images or videos."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, required=True, help="data_root used by the training recipe"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=["image", "video"], required=True)
    args = parser.parse_args()
    suffixes = (
        {".png", ".jpg", ".jpeg", ".webp"}
        if args.kind == "image"
        else {".mp4", ".mkv", ".avi", ".mov", ".webm"}
    )
    files = sorted(
        p.resolve()
        for p in args.input.rglob("*")
        if p.is_file() and p.suffix.lower() in suffixes
    )
    if not files:
        raise ValueError(f"No {args.kind} files found in {args.input}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(os.path.relpath(p, args.root.resolve()) + "\n" for p in files)
    )
    print(f"Wrote {len(files)} paths to {args.output}")


if __name__ == "__main__":
    main()
