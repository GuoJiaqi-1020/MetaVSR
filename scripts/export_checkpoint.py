"""Export an Accelerate/ZeRO checkpoint as a standalone Diffusers pipeline."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path


def export_checkpoint(checkpoint, base, output):
    checkpoint, base, output = map(Path, (checkpoint, base, output))
    if output.exists():
        raise FileExistsError(f"Refusing to replace {output}")
    required = [
        "transformer/config.json",
        "vae",
        "text_encoder",
        "tokenizer",
        "scheduler",
        "model_index.json",
    ]
    for item in required:
        if not (base / item).exists():
            raise FileNotFoundError(base / item)
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    from safetensors.torch import load_file, save_file

    if (checkpoint / "model.safetensors").is_file():
        state = load_file(str(checkpoint / "model.safetensors"), device="cpu")
    else:
        from deepspeed.utils.zero_to_fp32 import (
            get_fp32_state_dict_from_zero_checkpoint,
        )

        # DeepSpeed reads the tag from "latest". Older runs nested that file.
        zero_root = checkpoint
        nested = checkpoint / "pytorch_model"
        if not (checkpoint / "latest").is_file() and (nested / "latest").is_file():
            zero_root = nested
        state = get_fp32_state_dict_from_zero_checkpoint(str(zero_root))
    if not state:
        raise ValueError("Checkpoint contains no transformer tensors")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".metavsr-export-", dir=output.parent
    ) as temporary:
        staging = Path(temporary) / "pipeline"
        staging.mkdir()
        for item in required:
            source, target = base / item, staging / item
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, target)
            else:
                shutil.copy2(source, target)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in state.items()},
            str(staging / "transformer/diffusion_pytorch_model.safetensors"),
        )
        (staging / "metavsr_export.json").write_text(
            json.dumps(
                {
                    "checkpoint": checkpoint.name,
                    "base": base.name,
                    "tensor_count": len(state),
                },
                indent=2,
            )
            + "\n"
        )
        staging.rename(output)
    print(f"Exported pipeline: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--base", required=True, help="Complete initialization pipeline"
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.base, args.output)


if __name__ == "__main__":
    main()
