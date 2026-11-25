# Trainer state schema based on DOVE (https://github.com/zhengchen1999/DOVE/blob/main/finetune/schemas/state.py).
from pathlib import Path
from typing import Any, Dict, List

import torch
from pydantic import BaseModel


class State(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    train_frames: int
    train_height: int
    train_width: int

    image_frames: int = 1
    image_height: int = 0
    image_width: int = 0

    transformer_config: Dict[str, Any] = None

    weight_dtype: torch.dtype = torch.float32  # dtype for mixed precision training
    num_trainable_parameters: int = 0
    overwrote_max_train_steps: bool = False
    num_update_steps_per_epoch: int = 0
    total_batch_size_count: int = 0

    generator: torch.Generator | None = None

    validation_videos: List[Path] = []
    validation_ref_videos: List[Path | None] = []
    validation_ref_images: List[Path | None] = []
    validation_prompts: List[str] = []
    validation_images: List[Path | None] = []
    # Precomputed edge maps from ref (HQ) videos for validation; optional per-sample.
    validation_ref_edges: List[Path | None] = []

    using_deepspeed: bool = False
