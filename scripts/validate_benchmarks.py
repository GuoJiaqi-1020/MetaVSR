"""Run the main-table MetaVSR datasets with an exported checkpoint."""

import argparse
import subprocess
import sys
from pathlib import Path

DATASETS = ("UDM10", "SPMCS", "YouHQ40", "RealVSR", "MVSR4x", "MetaSPS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("datasets/test"))
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmarks"))
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=list(DATASETS)
    )
    parser.add_argument(
        "--check", action="store_true", help="Check configs without running models"
    )
    options = parser.parse_args()
    for dataset in options.datasets:
        root = options.data_root / dataset
        resolution = "[2,320,640]" if dataset == "SPMCS" else "[2,480,960]"
        command = [sys.executable, "validate.py", "--config", "configs/validation.yaml"]
        if options.check:
            command.append("--check")
        command += [
            "--set",
            f"model_path={options.model}",
            f"validation_dir={root}",
            f"canny_base_dir={root}",
            f"output_dir={options.output / dataset}",
            f"train_resolution={resolution}",
        ]
        if dataset in ("YouHQ40", "RealVSR", "MVSR4x"):
            command.append("val_auto_rotate_portrait=true")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
