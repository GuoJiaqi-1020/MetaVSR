"""The main-table metric protocol, shared by MetaVSR and external baselines."""

import logging
from pathlib import Path
import numpy as np
import torch
from PIL import Image

METRICS = ("psnr", "ssim", "lpips", "dists", "clipiqa")
PROTOCOL = "pyiqa-default-rgb-input-clip-mean-v1"


def create_metrics(device):
    import pyiqa

    return {name: pyiqa.create_metric(name, device=device).eval() for name in METRICS}


def read_frames(path):
    """Read ordered RGB PNG/JPEG frames or a video, returning FCHW in [0, 1]."""
    path = Path(path)
    if path.is_dir():
        paths = sorted(
            p for p in path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        arrays = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
    else:
        from decord import DECORDError
        from finetune.data_modules.utils import preprocess_video_match

        # Use the receiver's RGB decoding for videos in the paper benchmarks.
        try:
            return preprocess_video_match(path) / 255.0
        except (DECORDError, RuntimeError):
            logging.getLogger(__name__).warning(
                "Decord could not read %s. Trying PyAV.", path
            )

        import av

        with av.open(str(path)) as container:
            arrays = [
                frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)
            ]
    if not arrays:
        raise ValueError(f"No frames in {path}")
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float() / 255.0


def evaluate_pair(prediction, reference, models, device):
    from finetune.utils.metric_utils import evaluate_video_metrics

    if prediction.shape != reference.shape:
        raise ValueError(
            f"Aligned FCHW inputs required, got {tuple(prediction.shape)} vs {tuple(reference.shape)}"
        )
    return evaluate_video_metrics(prediction, reference, models=models, device=device)


def average_clips(records):
    if not records:
        raise ValueError("No evaluated clips")
    if any(set(record["metrics"]) != set(METRICS) for record in records):
        raise ValueError("All five main-table metrics are required for every clip")
    means = {
        name: round(float(np.mean([row["metrics"][name] for row in records])), 4)
        for name in METRICS
    }
    if not all(np.isfinite(value) for value in means.values()):
        raise ValueError("Nonfinite metric values; inspect the per-clip results")
    return means
