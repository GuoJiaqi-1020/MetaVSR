# Training arguments adapted from DOVE (https://github.com/zhengchen1999/DOVE/blob/main/finetune/schemas/args.py).
"""Configuration for the released two-stage MetaVSR training and validation paths."""

from pathlib import Path
from typing import List, Literal, Optional, Tuple
import datetime
from pydantic import BaseModel, ConfigDict, model_validator


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_path: Path
    model_name: Literal["metavsr-s1", "metavsr-s2"]
    model_type: Literal["real-sr", "real-sr-image-video"]
    training_type: Literal["sft"] = "sft"
    output_dir: Path = Path(
        "train_results/{:%Y-%m-%d-%H-%M-%S}".format(datetime.datetime.now())
    )
    report_to: Literal["tensorboard", "wandb", "all", "none"] | None = "none"
    tracker_name: str = "MetaVSR"
    data_root: Path
    image_data_root: Path | None = None
    caption_column: Path | None = None
    image_column: Path | None = None
    video_column: Path
    resume_from_checkpoint: Path | None = None
    seed: int | None = None
    train_epochs: int
    train_steps: int | None = None
    checkpointing_steps: int = 200
    checkpointing_limit: int = 10
    batch_size: int
    gradient_accumulation_steps: int = 1
    train_resolution: Tuple[int, int, int]
    video_resolution_schedule: Optional[List[Tuple[int, int, int]]] = None
    video_resolution_switch_steps: Optional[List[int]] = None
    image_resolution_schedule: Optional[List[Tuple[int, int, int]]] = None
    image_resolution_switch_steps: Optional[List[int]] = None
    crop_mode: str = "random_crop"
    mixed_precision: Literal["no", "fp16", "bf16"]
    learning_rate: float = 2e-05
    optimizer: str = "adamw"
    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1e-08
    weight_decay: float = 0.0001
    max_grad_norm: float = 1.0
    lr_scheduler: str = "constant_with_warmup"
    lr_warmup_steps: int = 100
    lr_num_cycles: int = 1
    lr_power: float = 1.0
    lr_warmup_type: str = "linear"
    num_workers: int = 8
    pin_memory: bool = True
    gradient_checkpointing: bool = True
    enable_slicing: bool = True
    enable_tiling: bool = True
    nccl_timeout: int = 1800
    stastic_frequency: int = 100
    do_validation: bool = False
    validation_steps: int | None = None
    validation_dir: Path | None = None
    validation_prompts: str | None = None
    validation_images: str | None = None
    validation_videos: str | None = None
    validation_ref_videos: str | None = None
    validation_ref_images: str | None = None
    val_first: bool = False
    val_only: bool = False
    gen_fps: int = 15
    raw_test: bool = False
    num_inference_steps: int = 50
    eval_metric_list: str = ""
    val_tiling_enabled: bool = False
    val_tiling_mode: Literal["fixed_pad"] = "fixed_pad"
    val_temporal_window_enabled: bool = True
    val_temporal_window_size: int = 25
    val_temporal_window_threshold: int = 40
    val_temporal_window_overlap: int = 4
    val_auto_rotate_portrait: bool = False
    is_cache: bool = True
    prompt_cache: str = "prompt_embeddings"
    empty_prompt: bool = True
    empty_ratio: float = 0.0
    sr_noise_step: int = 399
    degradation_config: str = "finetune/configs/degradation_image_video.yaml"
    sr_scale: int = 4
    image_ratio: float = 0.0
    enable_canny: bool = False
    canny_threshold1: float = 50.0
    canny_threshold2: float = 150.0
    canny_kernel_size: int = 5
    canny_sigma: float = 1.4
    canny_merge_method: Literal["omni"] = "omni"
    compress_rate: str = "0"
    canny_base_dir: Path = Path("datasets/test")
    use_perceptual_loss: bool = False
    dists_weight: float = 0.0
    frame_diff_weight: float = 0.0
    log_wandb_videos: bool = False

    @model_validator(mode="after")
    def check_recipe(self):
        if self.batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("Batch size and gradient accumulation must be positive")
        if self.sr_scale != 4:
            raise ValueError("The paper release supports 4x VSR")
        if self.canny_kernel_size < 1 or self.canny_kernel_size % 2 == 0:
            raise ValueError("Canny kernel size must be a positive odd integer")
        for prefix in ("video", "image"):
            schedule = getattr(self, prefix + "_resolution_schedule")
            switches = getattr(self, prefix + "_resolution_switch_steps")
            if schedule:
                if not switches or len(schedule) != len(switches) or switches[0] != 0:
                    raise ValueError(
                        "Each resolution schedule needs matching switch steps starting at zero"
                    )
                if switches != sorted(set(switches)):
                    raise ValueError("Resolution switch steps must strictly increase")
                if self.num_workers != 0:
                    raise ValueError("Scheduled resolutions require num_workers=0")
        if self.do_validation:
            if (
                self.validation_dir is None
                or not self.validation_videos
                or not self.validation_ref_videos
            ):
                raise ValueError(
                    "Validation requires a root, LQ manifest, and GT manifest"
                )
            if self.enable_canny and self.compress_rate in ("", "0"):
                raise ValueError(
                    "Metadata validation requires a decoded-edge manifest; GT edge fallback is disabled"
                )
        if self.val_only and not self.do_validation:
            raise ValueError("val_only requires do_validation")
        return self
