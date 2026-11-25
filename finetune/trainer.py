# Training loop adapted from the DOVE trainer (https://github.com/zhengchen1999/DOVE/blob/main/finetune/trainer.py).
import bisect
import hashlib
import json
import logging
import math
import multiprocessing
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pyiqa
import numpy as np
import diffusers
import torch
from torchvision import transforms
import transformers
import wandb
from accelerate.accelerator import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import (
    DistributedDataParallelKwargs,
    InitProcessGroupKwargs,
    ProjectConfiguration,
    gather_object,
    set_seed,
)
from diffusers.optimization import get_scheduler
from diffusers.pipelines import DiffusionPipeline
from diffusers.utils.export_utils import export_to_video
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from finetune.constants import LOG_LEVEL, LOG_NAME
from finetune.data_modules import RealSRDataset
from finetune.data_modules.utils import (
    load_images,
    load_prompts,
    load_videos,
    load_edge_videos,
    preprocess_video_with_resize,
    preprocess_video_match,
    crop_padded_video,
)
from finetune.evaluation import save_prediction_frames
from finetune.schemas import Args, Components, State
from finetune.utils import (
    cast_training_params,
    free_memory,
    get_intermediate_ckpt_path,
    get_latest_ckpt_path_to_resume_from,
    get_memory_statistics,
    get_optimizer,
    string_to_filename,
    unload_model,
    evaluate_video_metrics,
)

logger = get_logger(LOG_NAME, LOG_LEVEL)
_DTYPE_MAP = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


class Trainer:
    UNLOAD_LIST: List[str] = None

    def __init__(self, args: Args) -> None:
        self.args = args
        img_schedule = getattr(self.args, "image_resolution_schedule", None)
        if img_schedule:
            init_img = img_schedule[0]
        else:
            init_img = (1, self.args.train_resolution[1], self.args.train_resolution[2])
        self.state = State(
            weight_dtype=self.__get_training_dtype(),
            train_frames=self.args.train_resolution[0],
            train_height=self.args.train_resolution[1],
            train_width=self.args.train_resolution[2],
            image_frames=init_img[0],
            image_height=init_img[1],
            image_width=init_img[2],
        )
        self.components: Components = self.load_components()
        self.accelerator: Accelerator = None
        self.dataset: Dataset = None
        self.data_loader: DataLoader = None
        self.optimizer = None
        self.lr_scheduler = None
        self._init_distributed()
        self._init_logging()
        self._init_directories()
        self.state.using_deepspeed = self.accelerator.state.deepspeed_plugin is not None

    def _init_distributed(self):
        logging_dir = Path(self.args.output_dir, "logs")
        project_config = ProjectConfiguration(
            project_dir=self.args.output_dir, logging_dir=logging_dir
        )
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        init_process_group_kwargs = InitProcessGroupKwargs(
            backend="nccl", timeout=timedelta(seconds=self.args.nccl_timeout)
        )
        mixed_precision = (
            "no" if torch.backends.mps.is_available() else self.args.mixed_precision
        )
        report_to = (
            None
            if not self.args.report_to or self.args.report_to.lower() == "none"
            else self.args.report_to
        )
        accelerator = Accelerator(
            project_config=project_config,
            gradient_accumulation_steps=self.args.gradient_accumulation_steps,
            mixed_precision=mixed_precision,
            log_with=report_to,
            kwargs_handlers=[ddp_kwargs, init_process_group_kwargs],
        )
        if torch.backends.mps.is_available():
            accelerator.native_amp = False
        self.accelerator = accelerator
        ds_config = getattr(
            self.accelerator.state.deepspeed_plugin, "deepspeed_config", None
        )
        if ds_config is not None:
            if "optimizer" in ds_config:
                if self.args.optimizer == "adamw":
                    ds_config["optimizer"] = {
                        "type": "AdamW",
                        "params": {
                            "lr": self.args.learning_rate,
                            "betas": (self.args.beta1, self.args.beta2),
                            "eps": self.args.epsilon,
                            "weight_decay": self.args.weight_decay,
                            "torch_adam": True,
                            "adam_w_mode": True,
                        },
                    }
                else:
                    raise ValueError(f"Unsupported optimizer: {self.args.optimizer}")
            if "scheduler" in ds_config:
                if self.args.lr_scheduler == "constant_with_warmup":
                    ds_config["scheduler"] = {
                        "type": "WarmupLR",
                        "params": {
                            "warmup_min_lr": 0.0,
                            "warmup_max_lr": self.args.learning_rate,
                            "warmup_type": self.args.lr_warmup_type,
                            "warmup_num_steps": self.args.lr_warmup_steps,
                        },
                    }
                elif self.args.lr_scheduler == "decay_with_warmup":
                    ds_config["scheduler"] = {
                        "type": "WarmupDecayLR",
                        "params": {
                            "warmup_min_lr": 0.0,
                            "warmup_max_lr": self.args.learning_rate,
                            "warmup_type": self.args.lr_warmup_type,
                            "warmup_num_steps": self.args.lr_warmup_steps,
                            "total_num_steps": "auto",
                        },
                    }
                else:
                    raise ValueError(f"Unsupported scheduler: {self.args.lr_scheduler}")
            if "gradient_clipping" in ds_config:
                ds_config["gradient_clipping"] = self.args.max_grad_norm
        if self.args.seed is not None:
            set_seed(self.args.seed)

    def _init_logging(self) -> None:
        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt="%m/%d/%Y %H:%M:%S",
            level=LOG_LEVEL,
        )
        if self.accelerator.is_local_main_process:
            transformers.utils.logging.set_verbosity_warning()
            diffusers.utils.logging.set_verbosity_info()
        else:
            transformers.utils.logging.set_verbosity_error()
            diffusers.utils.logging.set_verbosity_error()
        logger.info("Initialized Trainer")
        logger.info(
            f"Accelerator state: \n{self.accelerator.state}", main_process_only=False
        )

    def _init_directories(self) -> None:
        if self.accelerator.is_main_process:
            self.args.output_dir = Path(self.args.output_dir)
            self.args.output_dir.mkdir(parents=True, exist_ok=True)

    def _apply_resolution_from_schedule(self, global_step: int) -> None:
        """Set state.train_frames/height/width from video_resolution_schedule for this step (per-step resolution)."""
        schedule = getattr(self.args, "video_resolution_schedule", None)
        if not schedule:
            return
        switch_steps = getattr(self.args, "video_resolution_switch_steps", None)
        if switch_steps is not None and len(switch_steps) == len(schedule):
            i = bisect.bisect_right(switch_steps, global_step) - 1
            i = max(0, i)
            resolution = schedule[i]
        else:
            resolution = schedule[global_step % len(schedule)]
        self.state.train_frames, self.state.train_height, self.state.train_width = (
            resolution
        )

    def _apply_image_resolution_from_schedule(self, global_step: int) -> None:
        """Set state.image_frames/height/width from image_resolution_schedule for this step."""
        schedule = getattr(self.args, "image_resolution_schedule", None)
        if not schedule:
            return
        switch_steps = getattr(self.args, "image_resolution_switch_steps", None)
        if switch_steps is not None and len(switch_steps) == len(schedule):
            i = bisect.bisect_right(switch_steps, global_step) - 1
            i = max(0, i)
            resolution = schedule[i]
        else:
            resolution = schedule[global_step % len(schedule)]
        self.state.image_frames, self.state.image_height, self.state.image_width = (
            resolution
        )

    def check_setting(self) -> None:
        if self.UNLOAD_LIST is None:
            logger.warning(
                "\x1b[91mNo unload_list specified for this Trainer. All components will be loaded to GPU during training.\x1b[0m"
            )
        else:
            for name in self.UNLOAD_LIST:
                if name not in self.components.model_fields:
                    raise ValueError(f"Invalid component name in unload_list: {name}")

    def prepare_models(self) -> None:
        logger.info("Initializing models")
        if self.components.vae is not None:
            if self.args.enable_slicing:
                self.components.vae.enable_slicing()
            if self.args.enable_tiling:
                self.components.vae.enable_tiling()
        self.state.transformer_config = self.components.transformer.config

    def prepare_dataset(self) -> None:
        logger.info("Initializing dataset and dataloader")
        if self.args.model_type == "real-sr":
            self.dataset = RealSRDataset(
                **self.args.model_dump(),
                device=self.accelerator.device,
                max_num_frames=self.state.train_frames,
                height=self.state.train_height,
                width=self.state.train_width,
                trainer=self,
            )
        elif self.args.model_type == "real-sr-image-video":
            self.dataset = RealSRDataset(
                **self.args.model_dump(),
                device=self.accelerator.device,
                max_num_frames=self.state.train_frames,
                height=self.state.train_height,
                width=self.state.train_width,
                trainer=self,
            )
        else:
            raise ValueError(f"Invalid model type: {self.args.model_type}")
        self.components.vae.requires_grad_(False)
        self.components.text_encoder.requires_grad_(False)
        self.components.vae = self.components.vae.to(
            self.accelerator.device, dtype=self.state.weight_dtype
        )
        self.components.text_encoder = self.components.text_encoder.to(
            self.accelerator.device, dtype=self.state.weight_dtype
        )
        if False or False:
            logger.info("Precomputing latent for video and prompt embedding ...")
            tmp_data_loader = torch.utils.data.DataLoader(
                self.dataset,
                collate_fn=self.collate_fn,
                batch_size=1,
                num_workers=0,
                pin_memory=self.args.pin_memory,
            )
            tmp_data_loader = self.accelerator.prepare_data_loader(tmp_data_loader)
            for _ in tmp_data_loader:
                ...
            self.accelerator.wait_for_everyone()
            logger.info("Precomputing latent for video and prompt embedding ... Done")
            unload_model(self.components.vae)
            unload_model(self.components.text_encoder)
            free_memory()
        else:
            logger.info(
                "Precomputing latent for video and prompt embedding is not required"
            )
        effective_num_workers = self.args.num_workers
        if effective_num_workers > 0 and (not self.args.is_cache or not False):
            logger.warning(
                f"Setting num_workers=0 because is_cache={self.args.is_cache} and is_latent={False}. Models with gradient_checkpointing cannot be pickled for multiprocessing workers."
            )
            effective_num_workers = 0
        if (
            getattr(self.args, "video_resolution_schedule", None)
            and effective_num_workers > 0
        ):
            logger.warning(
                "Setting num_workers=0 because video_resolution_schedule is set; per-step resolution must be read from trainer state in the main process."
            )
            effective_num_workers = 0
        multiprocessing_context = (
            multiprocessing.get_context("spawn") if effective_num_workers > 0 else None
        )
        self.data_loader = torch.utils.data.DataLoader(
            self.dataset,
            collate_fn=self.collate_fn,
            batch_size=self.args.batch_size,
            num_workers=effective_num_workers,
            pin_memory=self.args.pin_memory,
            shuffle=True,
            multiprocessing_context=multiprocessing_context,
        )

    def prepare_trainable_parameters(self):
        logger.info("Initializing trainable parameters")
        weight_dtype = self.state.weight_dtype
        if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
            raise ValueError(
                "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
            )
        for attr_name, component in vars(self.components).items():
            if hasattr(component, "requires_grad_"):
                if True and attr_name == "transformer":
                    component.requires_grad_(True)
                else:
                    component.requires_grad_(False)
        ignore_list = ["transformer"] + self.UNLOAD_LIST
        self.__move_components_to_device(dtype=weight_dtype, ignore_list=ignore_list)
        if self.args.gradient_checkpointing:
            self.components.transformer.enable_gradient_checkpointing()

    def prepare_optimizer(self) -> None:
        logger.info("Initializing optimizer and lr scheduler")
        models_to_cast = [self.components.transformer]
        cast_training_params(models_to_cast, dtype=torch.float32)
        trainable_parameters = list(
            filter(lambda p: p.requires_grad, self.components.transformer.parameters())
        )
        self.save_trainable_param_status()
        transformer_parameters_with_lr = {
            "params": trainable_parameters,
            "lr": self.args.learning_rate,
        }
        params_to_optimize = [transformer_parameters_with_lr]
        self.state.num_trainable_parameters = sum(
            (p.numel() for p in trainable_parameters)
        )
        use_deepspeed_opt = (
            self.accelerator.state.deepspeed_plugin is not None
            and "optimizer" in self.accelerator.state.deepspeed_plugin.deepspeed_config
        )
        optimizer = get_optimizer(
            params_to_optimize=params_to_optimize,
            optimizer_name=self.args.optimizer,
            learning_rate=self.args.learning_rate,
            beta1=self.args.beta1,
            beta2=self.args.beta2,
            epsilon=self.args.epsilon,
            weight_decay=self.args.weight_decay,
            use_deepspeed=use_deepspeed_opt,
        )
        num_update_steps_per_epoch = math.ceil(
            len(self.data_loader) / self.args.gradient_accumulation_steps
        )
        if self.args.train_steps is None:
            self.args.train_steps = self.args.train_epochs * num_update_steps_per_epoch
            self.state.overwrote_max_train_steps = True
        use_deepspeed_lr_scheduler = (
            self.accelerator.state.deepspeed_plugin is not None
            and "scheduler" in self.accelerator.state.deepspeed_plugin.deepspeed_config
        )
        total_training_steps = self.args.train_steps * self.accelerator.num_processes
        num_warmup_steps = self.args.lr_warmup_steps * self.accelerator.num_processes
        if use_deepspeed_lr_scheduler:
            from accelerate.utils import DummyScheduler

            lr_scheduler = DummyScheduler(
                name=self.args.lr_scheduler,
                optimizer=optimizer,
                total_num_steps=total_training_steps,
                num_warmup_steps=num_warmup_steps,
            )
        else:
            lr_scheduler = get_scheduler(
                name=self.args.lr_scheduler,
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=total_training_steps,
                num_cycles=self.args.lr_num_cycles,
                power=self.args.lr_power,
            )
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

    def prepare_for_training(self) -> None:
        if self.args.use_perceptual_loss:
            if self.args.dists_weight > 0:
                self.dists_loss = pyiqa.create_metric(
                    "dists", device=self.accelerator.device, as_loss=True
                )
        (
            self.components.transformer,
            self.optimizer,
            self.data_loader,
            self.lr_scheduler,
        ) = self.accelerator.prepare(
            self.components.transformer,
            self.optimizer,
            self.data_loader,
            self.lr_scheduler,
        )
        num_update_steps_per_epoch = math.ceil(
            len(self.data_loader) / self.args.gradient_accumulation_steps
        )
        if self.state.overwrote_max_train_steps:
            self.args.train_steps = self.args.train_epochs * num_update_steps_per_epoch
        self.args.train_epochs = math.ceil(
            self.args.train_steps / num_update_steps_per_epoch
        )
        self.state.num_update_steps_per_epoch = num_update_steps_per_epoch

    def prepare_for_validation(self):
        validation_videos = load_videos(
            self.args.validation_dir / self.args.validation_videos
        )
        validation_ref_videos = load_videos(
            self.args.validation_dir / self.args.validation_ref_videos
        )
        if self.args.validation_images is not None:
            validation_images = load_images(
                self.args.validation_dir / self.args.validation_images
            )
        else:
            validation_images = [None] * len(validation_videos)
        if self.args.validation_ref_images is not None:
            validation_ref_images = load_images(
                self.args.validation_dir / self.args.validation_ref_images
            )
        else:
            validation_ref_images = [None] * len(validation_videos)
        if self.args.validation_prompts is not None:
            validation_prompts = load_prompts(
                self.args.validation_dir / self.args.validation_prompts, keep_empty=True
            )
        else:
            validation_prompts = [""] * len(validation_videos)
        self.state.validation_prompts = validation_prompts
        self.state.validation_images = validation_images
        self.state.validation_videos = validation_videos
        self.state.validation_ref_videos = validation_ref_videos
        self.state.validation_ref_images = validation_ref_images
        self.state.validation_ref_edges = [None] * len(validation_videos)
        if (
            self.args.compress_rate
            and self.args.compress_rate != "0"
            and self.args.enable_canny
        ):
            self.state.validation_ref_edges = load_edge_videos(
                base_dir=Path(self.args.canny_base_dir),
                compress_rate=self.args.compress_rate,
            )

        expected = len(validation_videos)
        if not expected:
            raise ValueError("The validation manifest is empty")
        clip_ids = [path.stem for path in validation_videos]
        unique_ids = set(clip_ids)
        if len(unique_ids) != expected:
            raise ValueError(
                "LQ clip IDs must be unique because they name the output files"
            )
        if len(validation_prompts) != expected:
            raise ValueError(
                f"Expected {expected} validation prompts, found {len(validation_prompts)}"
            )
        for name, paths in [
            ("LQ", validation_videos),
            ("GT", validation_ref_videos),
            ("metadata", self.state.validation_ref_edges),
            ("image", validation_images),
            ("reference image", validation_ref_images),
        ]:
            if len(paths) != expected:
                raise ValueError(
                    f"{name} manifest has {len(paths)} entries; expected {expected}"
                )
            for path in paths:
                if path is not None and not Path(path).is_file():
                    raise FileNotFoundError(path)
            if name in ("GT", "metadata") and paths[0] is not None:
                ids = [path.stem for path in paths]
                if name == "metadata":
                    # MetaSPS adds the retention level to its decoded edge filenames.
                    ids = [
                        s if s in unique_ids else re.sub(r"_top\d+p$", "", s)
                        for s in ids
                    ]
                # Custom names can differ, but a known ID must match its LQ row.
                if any(
                    actual in unique_ids and actual != expected_id
                    for actual, expected_id in zip(ids, clip_ids)
                ):
                    raise ValueError(f"{name} clip order differs from the LQ manifest")

        self.eval_metric_list = None
        if self.args.eval_metric_list:
            self.eval_metric_list = {}
            for metric in self.args.eval_metric_list.split(","):
                name = metric.strip().lower()
                try:
                    self.eval_metric_list[name] = (
                        pyiqa.create_metric(name).to(self.accelerator.device).eval()
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to initialize required metric {name}"
                    ) from e

    def prepare_trackers(self) -> None:
        logger.info("Initializing trackers")
        exp_name = self.args.output_dir.name
        tracker_name = True
        self.accelerator.init_trackers(
            tracker_name,
            config=self.args.model_dump(),
            init_kwargs={"wandb": {"name": exp_name}},
        )

    def train(self) -> None:
        logger.info("Starting training")
        memory_statistics = get_memory_statistics()
        logger.info(
            f"Memory before training start: {json.dumps(memory_statistics, indent=4)}"
        )
        self.state.total_batch_size_count = (
            self.args.batch_size
            * self.accelerator.num_processes
            * self.args.gradient_accumulation_steps
        )
        info = {
            "trainable parameters": self.state.num_trainable_parameters,
            "total samples": len(self.dataset),
            "train epochs": self.args.train_epochs,
            "train steps": self.args.train_steps,
            "batches per device": self.args.batch_size,
            "total batches observed per epoch": len(self.data_loader),
            "train batch size total count": self.state.total_batch_size_count,
            "gradient accumulation steps": self.args.gradient_accumulation_steps,
        }
        logger.info(f"Training configuration: {json.dumps(info, indent=4)}")
        global_step = 0
        first_epoch = 0
        initial_global_step = 0
        resume_from_checkpoint_path, initial_global_step, global_step, first_epoch = (
            get_latest_ckpt_path_to_resume_from(
                resume_from_checkpoint=self.args.resume_from_checkpoint,
                num_update_steps_per_epoch=self.state.num_update_steps_per_epoch,
            )
        )
        if resume_from_checkpoint_path is not None:
            self.accelerator.load_state(resume_from_checkpoint_path)
        if self.args.do_validation and getattr(self.args, "val_first", False):
            free_memory()
            logger.info("Validation setting: val_first={}".format(self.args.val_first))
            self.validate(global_step)
            if getattr(self.args, "val_only", False):
                exit(0)
        progress_bar = tqdm(
            range(0, self.args.train_steps),
            initial=initial_global_step,
            desc="Training steps",
            disable=not self.accelerator.is_local_main_process,
        )
        accelerator = self.accelerator
        generator = torch.Generator(device=accelerator.device)
        if self.args.seed is not None:
            generator = generator.manual_seed(self.args.seed)
        self.state.generator = generator
        self.save_args_and_state()
        free_memory()
        schedule = getattr(self.args, "video_resolution_schedule", None)
        if schedule:
            self._apply_resolution_from_schedule(initial_global_step)
        img_schedule = getattr(self.args, "image_resolution_schedule", None)
        if img_schedule:
            self._apply_image_resolution_from_schedule(initial_global_step)
        for epoch in range(first_epoch, self.args.train_epochs):
            logger.debug(f"Starting epoch ({epoch + 1}/{self.args.train_epochs})")
            self.components.transformer.train()
            models_to_accumulate = [self.components.transformer]
            for step, batch in enumerate(self.data_loader):
                logger.debug(f"Starting step {step + 1}")
                logs = {}
                with accelerator.accumulate(models_to_accumulate):
                    result = self.compute_loss(batch)
                    if isinstance(result, tuple):
                        loss, loss_dict = result
                    else:
                        loss = result
                        loss_dict = {"loss": loss.detach().item()}
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        if accelerator.distributed_type == DistributedType.DEEPSPEED:
                            grad_norm = (
                                self.components.transformer.get_global_grad_norm()
                            )
                            if torch.is_tensor(grad_norm):
                                grad_norm = grad_norm.item()
                        else:
                            grad_norm = accelerator.clip_grad_norm_(
                                self.components.transformer.parameters(),
                                self.args.max_grad_norm,
                            )
                            if torch.is_tensor(grad_norm):
                                grad_norm = grad_norm.item()
                        logs["grad_norm"] = grad_norm
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                if accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1
                    self.__maybe_save_checkpoint(global_step)
                logs.update(loss_dict)
                logs["lr"] = self.lr_scheduler.get_last_lr()[0]
                progress_bar.set_postfix(logs)
                should_run_validation = (
                    self.args.do_validation
                    and global_step % self.args.validation_steps == 0
                    and (global_step != 0)
                )
                if global_step % self.args.stastic_frequency == 0:
                    memory_statistics = get_memory_statistics()
                    logger.info(
                        f"Memory after iteration {global_step} (frequency: {self.args.stastic_frequency}): {json.dumps(memory_statistics, indent=4)}"
                    )
                if should_run_validation:
                    del loss
                    free_memory()
                    self.validate(global_step)
                accelerator.log(logs, step=global_step)
                if schedule:
                    self._apply_resolution_from_schedule(global_step + 1)
                if img_schedule:
                    self._apply_image_resolution_from_schedule(global_step + 1)
                if global_step >= self.args.train_steps:
                    break
        accelerator.wait_for_everyone()
        self.__maybe_save_checkpoint(global_step, must_save=True)
        if self.args.do_validation:
            free_memory()
            self.validate(global_step)
        del self.components
        free_memory()
        memory_statistics = get_memory_statistics()
        logger.info(
            f"Memory after training end: {json.dumps(memory_statistics, indent=4)}"
        )
        accelerator.end_training()

    def _validate_video_with_spatial_tiling(
        self,
        prompt: str,
        image: Any,
        video: torch.Tensor,
        ref_video: torch.Tensor,
        ref_edges: Any,
        pipe: Any,
    ) -> List[Tuple[str, Any]]:
        """
        Run validation_step on spatial tiles and stitch outputs with feather weights.
        fixed_pad: window starts follow fixed_pad_tile_windows(H,W,train_h,train_w). On an axis,
        use native length min(train_*, extent) only when that axis has a single window (n_y==1 or
        n_x==1); if multiple windows along H or W, that dimension uses full train_h/train_w with
        zero-pad as before. Feather uses ov_h/ov_x separately.
        Returns the same format as validation_step: e.g. [("video", tensor [C,F,H,W] in ~[0,1])].
        """
        from finetune.utils.validation_tiling import (
            crop_with_zero_pad_2d,
            feather_weight_2d,
            fixed_pad_tile_windows,
            resize_video_nchw,
            stitched_tensor_to_cfhw,
            validation_artifact_to_fchw_float,
        )

        F, C, H, W = video.shape
        train_h = int(self.state.train_height)
        train_w = int(self.state.train_width)
        tiling_mode = str(getattr(self.args, "val_tiling_mode", "fixed_pad")).lower()
        device_cpu = torch.device("cpu")
        acc = torch.zeros(F, C, H, W, device=device_cpu, dtype=torch.float32)
        wsum = torch.zeros(F, 1, H, W, device=device_cpu, dtype=torch.float32)
        if tiling_mode != "fixed_pad":
            logger.warning(
                f"Unsupported val_tiling_mode={tiling_mode}, fallback to fixed_pad"
            )
        starts, ov_h, ov_w, n_y, n_x = fixed_pad_tile_windows(H, W, train_h, train_w)
        logger.info(
            f"Tiled validation (fixed_pad): {len(starts)} windows on {H}x{W} (grid={n_y}x{n_x}, max_tile={train_h}x{train_w}, inferred_overlap={ov_h}x{ov_w})"
        )
        for y0, x0 in starts:
            if n_y <= 1:
                th_eff = min(train_h, H - y0)
            else:
                th_eff = train_h
            if n_x <= 1:
                tw_eff = min(train_w, W - x0)
            else:
                tw_eff = train_w
            if th_eff <= 0 or tw_eff <= 0:
                continue
            v_in, vmask = crop_with_zero_pad_2d(video, y0, x0, th_eff, tw_eff)
            rv_in, _ = crop_with_zero_pad_2d(ref_video, y0, x0, th_eff, tw_eff)
            re_in, _ = (
                crop_with_zero_pad_2d(ref_edges, y0, x0, th_eff, tw_eff)
                if isinstance(ref_edges, torch.Tensor)
                else (None, None)
            )
            w2d_base = feather_weight_2d(
                th_eff, tw_eff, ov_h, ov_w, device_cpu, torch.float32
            ).view(1, 1, th_eff, tw_eff)
            video_pil_tile = v_in.round().clamp(0, 255).to(torch.uint8)
            video_pil_tile = [
                Image.fromarray(fr.permute(1, 2, 0).cpu().numpy())
                for fr in video_pil_tile
            ]
            va = self.validation_step(
                {
                    "prompt": prompt,
                    "image": image,
                    "video": video_pil_tile,
                    "video_tensor": v_in,
                    "ref_video": rv_in,
                    "ref_edges": re_in,
                },
                pipe,
            )
            tile_fchw = validation_artifact_to_fchw_float(va[0][1], device_cpu)
            if tile_fchw.shape[2] != th_eff or tile_fchw.shape[3] != tw_eff:
                tile_fchw = resize_video_nchw(tile_fchw, th_eff, tw_eff)
            y1 = min(y0 + th_eff, H)
            x1 = min(x0 + tw_eff, W)
            vh = y1 - y0
            vw = x1 - x0
            if vh <= 0 or vw <= 0:
                continue
            tile_valid = tile_fchw[:, :, :vh, :vw]
            w2d = (w2d_base * vmask.to(device_cpu, dtype=torch.float32))[:, :, :vh, :vw]
            w2d = w2d.expand(F, 1, vh, vw)
            acc[:, :, y0:y1, x0:x1] += tile_valid * w2d
            wsum[:, :, y0:y1, x0:x1] += w2d
        pred_fchw = acc / wsum.clamp(min=1e-06)
        pred_cfhw = stitched_tensor_to_cfhw(pred_fchw)
        return [("video", pred_cfhw)]

    def _rot90_any(self, x: Any, k: int) -> Any:
        """Rotate a 4D [F, C, H, W] tensor (or a list/tuple of such) by k*90 degrees
        in the spatial plane. Non-tensors pass through unchanged.
        """
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            if x.dim() == 4:
                return torch.rot90(x, k=int(k), dims=[-2, -1]).contiguous()
            return x
        if isinstance(x, list):
            return [self._rot90_any(item, k) for item in x]
        if isinstance(x, tuple):
            return tuple((self._rot90_any(item, k) for item in x))
        return x

    def _rotate_pil_list(self, frames: Any, k: int) -> Any:
        """Rotate a list of PIL images by k*90 degrees. k>0 is CCW, k<0 is CW.

        Uses Image.ROTATE_{90,180,270} (all measured CCW by PIL convention).
        """
        if not isinstance(frames, (list, tuple)):
            return frames
        k_mod = int(k) % 4
        if k_mod == 0:
            return frames
        op = {1: Image.ROTATE_90, 2: Image.ROTATE_180, 3: Image.ROTATE_270}[k_mod]
        rotated = [
            im.transpose(op) if isinstance(im, Image.Image) else im for im in frames
        ]
        return type(frames)(rotated) if isinstance(frames, tuple) else rotated

    def _slice_temporal(self, x: Any, t0: int, t1: int) -> Any:
        """Slice temporal axis [t0:t1] for different argument types used by validation.

        - torch.Tensor with shape [F, C, H, W] -> [t1-t0, C, H, W]
        - list/tuple -> element-wise slice
        - None or other -> pass through
        """
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            if x.dim() == 4:
                return x[t0:t1]
            return x
        if isinstance(x, (list, tuple)):
            out = [self._slice_temporal(item, t0, t1) for item in x]
            return type(x)(out) if isinstance(x, tuple) else out
        return x

    def _validate_video_with_temporal_windowing(
        self,
        prompt: str,
        image: Any,
        video: torch.Tensor,
        ref_video: torch.Tensor,
        ref_edges: Any,
        pipe: Any,
        use_spatial_tiling: bool,
    ) -> List[Tuple[str, Any]]:
        """
        Run validation on long videos by splitting the time axis into overlapping
        windows, reconstructing each window independently and blending with
        temporal feather weights. The spatial path (tiled / full-frame) is
        delegated to ``_validate_video_with_spatial_tiling`` or ``validation_step``
        per window.

        Inputs are full-resolution tensors in [0, 255] with shape [F, C, H, W]
        (video / ref_video / ref_edges).

        Returns the same artifact format as ``validation_step``:
            ``[("video", pred_cfhw)]`` where pred_cfhw has shape [C, F, H, W]
            in [0, 1] on CPU.
        """
        from finetune.utils.validation_tiling import (
            feather_weight_1d,
            stitched_tensor_to_cfhw,
            temporal_window_starts,
            validation_artifact_to_fchw_float,
        )

        F, C, H, W = video.shape
        win_cfg = int(getattr(self.args, "val_temporal_window_size", 25))
        ov_cfg = int(getattr(self.args, "val_temporal_window_overlap", 4))
        starts, win_eff, ov_used = temporal_window_starts(F, win_cfg, ov_cfg)
        logger.info(
            f"Temporal windowed validation: {len(starts)} windows on F={F} (win={win_eff}, overlap={ov_used}, starts={starts}, spatial_tiling={use_spatial_tiling})"
        )
        device_cpu = torch.device("cpu")
        acc = torch.zeros(F, C, H, W, device=device_cpu, dtype=torch.float32)
        wsum = torch.zeros(F, 1, 1, 1, device=device_cpu, dtype=torch.float32)
        for t0 in starts:
            t1 = min(t0 + win_eff, F)
            cur_len = t1 - t0
            v_win = video[t0:t1]
            rv_win = (
                ref_video[t0:t1] if isinstance(ref_video, torch.Tensor) else ref_video
            )
            re_win = self._slice_temporal(ref_edges, t0, t1)
            if use_spatial_tiling:
                va = self._validate_video_with_spatial_tiling(
                    prompt, image, v_win, rv_win, re_win, pipe
                )
                tile_out = va[0][1]
                if isinstance(tile_out, torch.Tensor) and tile_out.dim() == 4:
                    tile_fchw = (
                        tile_out.permute(1, 0, 2, 3)
                        .contiguous()
                        .to(device=device_cpu, dtype=torch.float32)
                    )
                else:
                    tile_fchw = validation_artifact_to_fchw_float(tile_out, device_cpu)
            else:
                video_pil_win = v_win.round().clamp(0, 255).to(torch.uint8)
                video_pil_win = [
                    Image.fromarray(fr.permute(1, 2, 0).cpu().numpy())
                    for fr in video_pil_win
                ]
                va = self.validation_step(
                    {
                        "prompt": prompt,
                        "image": image,
                        "video": video_pil_win,
                        "video_tensor": v_win,
                        "ref_video": rv_win,
                        "ref_edges": re_win,
                    },
                    pipe,
                )
                tile_fchw = validation_artifact_to_fchw_float(va[0][1], device_cpu)
            if tile_fchw.shape[0] > cur_len:
                tile_fchw = tile_fchw[:cur_len]
            elif tile_fchw.shape[0] < cur_len:
                pad_n = cur_len - tile_fchw.shape[0]
                last = tile_fchw[-1:].expand(pad_n, -1, -1, -1)
                tile_fchw = torch.cat([tile_fchw, last], dim=0)
            w1d = feather_weight_1d(cur_len, ov_used, device_cpu, torch.float32)
            w_t = w1d.view(cur_len, 1, 1, 1)
            acc[t0:t1] += tile_fchw * w_t
            wsum[t0:t1] += w_t
            free_memory()
        pred_fchw = acc / wsum.clamp(min=1e-06)
        pred_cfhw = stitched_tensor_to_cfhw(pred_fchw)
        return [("video", pred_cfhw)]

    def validate(self, step: int) -> None:
        logger.info("Starting validation")
        accelerator = self.accelerator
        num_validation_samples = len(self.state.validation_prompts)
        if num_validation_samples == 0:
            logger.warning("No validation samples found. Skipping validation.")
            return
        self.components.transformer.eval()
        torch.set_grad_enabled(False)

        def _get_module_device_dtype(module):
            try:
                p = next(module.parameters())
                return (p.device, p.dtype)
            except Exception:
                return (None, None)

        pre_val_placement = {}
        for _name in ["vae", "text_encoder"]:
            _mod = getattr(self.components, _name, None)
            if _mod is None:
                continue
            dev, dt = _get_module_device_dtype(_mod)
            if dev is not None:
                pre_val_placement[_name] = (dev, dt)
        memory_statistics = get_memory_statistics()
        logger.info(
            f"Memory before validation start: {json.dumps(memory_statistics, indent=4)}"
        )
        pipe = self.initialize_pipeline()
        if self.state.using_deepspeed:
            self.__move_components_to_device(
                dtype=self.state.weight_dtype, ignore_list=["transformer"]
            )
        else:
            pipe.enable_model_cpu_offload(device=self.accelerator.device)
            pipe = pipe.to(dtype=self.state.weight_dtype)
        all_processes_artifacts = []
        all_processes_metrics = []
        per_clip_metrics = []
        all_processes_lq_metrics: List[Optional[Dict[str, Any]]] = []
        if (
            self.state.using_deepspeed
            and self.accelerator.deepspeed_plugin.zero_stage != 3
        ):
            validation_indices = list(
                range(
                    accelerator.process_index,
                    num_validation_samples,
                    accelerator.num_processes,
                )
            )
        else:
            validation_indices = list(range(num_validation_samples))
        val_progress_bar = tqdm(
            validation_indices,
            desc=f"Validation samples (step {step})",
            disable=not accelerator.is_local_main_process,
            leave=False,
        )
        for i in val_progress_bar:
            if (
                self.state.using_deepspeed
                and self.accelerator.deepspeed_plugin.zero_stage != 3
            ):
                if i % accelerator.num_processes != accelerator.process_index:
                    continue
            prompt = self.state.validation_prompts[i]
            image = self.state.validation_images[i]
            video = self.state.validation_videos[i]
            ref_video = self.state.validation_ref_videos[i]
            name_file = Path(video).stem
            ref_edges = self.state.validation_ref_edges[i]
            use_spatial_tiling = False
            video_pil = None
            if video is not None:
                if ref_video is not None:
                    if self.args.raw_test:
                        ref_video = preprocess_video_match(ref_video)
                    else:
                        ref_video = preprocess_video_with_resize(
                            ref_video,
                            self.state.train_frames,
                            self.state.train_height,
                            self.state.train_width,
                        )
                H_, W_ = (ref_video.shape[2], ref_video.shape[3])
                if self.args.raw_test:
                    video = preprocess_video_match(
                        video,
                        is_match=True,
                        target_height=H_,
                        target_width=W_,
                        expected_frames=ref_video.shape[0],
                    )
                else:
                    video = preprocess_video_with_resize(
                        video,
                        self.state.train_frames,
                        self.state.train_height,
                        self.state.train_width,
                    )
                if ref_edges is None:
                    if self.args.enable_canny:
                        raise ValueError(
                            "MetaVSR validation requires a decoded, transmitted edge stream."
                        )
                elif getattr(self.args, "enable_canny", False):
                    if self.args.raw_test:
                        ref_edges = preprocess_video_match(
                            ref_edges, is_match=True, expected_frames=ref_video.shape[0]
                        )
                    else:
                        ref_edges = preprocess_video_with_resize(
                            ref_edges,
                            self.state.train_frames,
                            self.state.train_height,
                            self.state.train_width,
                        )
                    if ref_edges.dim() == 4 and ref_edges.shape[1] == 3:
                        ref_edges = ref_edges.max(dim=1, keepdim=True).values
                    if ref_edges.max() - ref_edges.min() != 0:
                        ref_edges = (ref_edges > 127.5).to(ref_edges.dtype) * 255.0
                    else:
                        ref_edges = torch.zeros_like(ref_edges)
                else:
                    ref_edges = None
                video_pil = video.round().clamp(0, 255).to(torch.uint8)
                video_pil = [
                    Image.fromarray(frame.permute(1, 2, 0).cpu().numpy())
                    for frame in video_pil
                ]
                rotated_for_inference = False
                if (
                    bool(getattr(self.args, "val_auto_rotate_portrait", False))
                    and isinstance(ref_video, torch.Tensor)
                    and (ref_video.dim() == 4)
                    and (ref_video.shape[2] > ref_video.shape[3])
                ):
                    logger.info(
                        f"Auto-rotating portrait video '{name_file}' (H={ref_video.shape[2]}>W={ref_video.shape[3]}) 90 deg CCW for inference."
                    )
                    video = self._rot90_any(video, k=1)
                    ref_video = self._rot90_any(ref_video, k=1)
                    ref_edges = self._rot90_any(ref_edges, k=1)
                    rotated_for_inference = True
                if getattr(self.args, "val_tiling_enabled", False):
                    _, _, _Hn, _Wn = video.shape
                    _mth = int(self.state.train_height)
                    _mtw = int(self.state.train_width)
                    use_spatial_tiling = _Hn > _mth or _Wn > _mtw
                use_temporal_windowing = False
                if bool(getattr(self.args, "val_temporal_window_enabled", False)):
                    _Fn = int(video.shape[0])
                    _thr = int(getattr(self.args, "val_temporal_window_threshold", 40))
                    _win = int(getattr(self.args, "val_temporal_window_size", 25))
                    use_temporal_windowing = _Fn > _thr and _Fn > _win
            logger.debug(
                f"Validating sample {i + 1}/{num_validation_samples} on process {accelerator.process_index}. Prompt: {prompt}",
                main_process_only=False,
            )
            if video is not None and use_temporal_windowing:
                validation_artifacts = self._validate_video_with_temporal_windowing(
                    prompt,
                    image,
                    video,
                    ref_video,
                    ref_edges,
                    pipe,
                    use_spatial_tiling=use_spatial_tiling,
                )
            elif video is not None and use_spatial_tiling:
                validation_artifacts = self._validate_video_with_spatial_tiling(
                    prompt, image, video, ref_video, ref_edges, pipe
                )
            else:
                validation_artifacts = self.validation_step(
                    {
                        "prompt": prompt,
                        "image": image,
                        "video": video_pil,
                        "video_tensor": video,
                        "ref_video": ref_video,
                        "ref_edges": ref_edges,
                    },
                    pipe,
                )
            logger.info(f"{name_file}: {prompt}")
            if (
                self.state.using_deepspeed
                and self.accelerator.deepspeed_plugin.zero_stage == 3
                and (not accelerator.is_main_process)
            ):
                continue
            if rotated_for_inference:
                art_val = validation_artifacts[0][1]
                if isinstance(art_val, torch.Tensor):
                    validation_artifacts = [
                        (validation_artifacts[0][0], self._rot90_any(art_val, k=-1))
                    ]
                elif isinstance(art_val, (list, tuple)):
                    validation_artifacts = [
                        (
                            validation_artifacts[0][0],
                            self._rotate_pil_list(art_val, k=-1),
                        )
                    ]
                video = self._rot90_any(video, k=-1)
                ref_video = self._rot90_any(ref_video, k=-1)
            if isinstance(validation_artifacts[0][1], torch.Tensor):
                validation_artifacts_tensor = validation_artifacts[0][1].to(
                    torch.float32
                )
                validation_artifacts_tensor = validation_artifacts_tensor.permute(
                    1, 0, 2, 3
                ).contiguous()
                target_f, _, target_h, target_w = ref_video.shape
                validation_artifacts_tensor = validation_artifacts_tensor[
                    :target_f, :, :target_h, :target_w
                ]
                _video_tensor = (
                    (validation_artifacts_tensor * 255).clamp(0, 255).to(torch.uint8)
                )
                pil_frames = [
                    Image.fromarray(frame.permute(1, 2, 0).cpu().numpy())
                    for frame in _video_tensor
                ]
                validation_artifacts = [("video", pil_frames)]
            else:
                validation_artifacts = [
                    ("video", crop_padded_video(validation_artifacts[0][1], ref_video))
                ]
                transform = transforms.ToTensor()
                validation_artifacts_tensor = torch.stack(
                    [transform(frame) for frame in validation_artifacts[0][1]], dim=0
                ).to(torch.float32)
            if self.args.val_only:
                frame_dir = Path(self.args.output_dir) / "frames" / name_file
                save_prediction_frames(validation_artifacts[0][1], frame_dir)
            ref_video_norm: Optional[torch.Tensor] = None
            if ref_video is not None:
                ref_video_norm = ref_video.to(torch.float32).clamp(0, 255) / 255.0
            ref_video = ref_video_norm
            if self.eval_metric_list is not None:
                try:
                    results_dict = evaluate_video_metrics(
                        pred_video=validation_artifacts_tensor,
                        ref_video=ref_video_norm,
                        models=self.eval_metric_list,
                        device=self.accelerator.device,
                        name=name_file,
                    )
                    all_processes_metrics.append(results_dict)
                    per_clip_metrics.append(
                        {"clip": name_file, "metrics": results_dict}
                    )
                    if video is not None and ref_video_norm is not None:
                        lq_video_norm = video.to(torch.float32).clamp(0, 255) / 255.0
                        lq_results = evaluate_video_metrics(
                            pred_video=lq_video_norm,
                            ref_video=ref_video_norm,
                            models=self.eval_metric_list,
                            device=self.accelerator.device,
                            name=f"{name_file}_lq_resized",
                        )
                        all_processes_lq_metrics.append(lq_results)
                    else:
                        all_processes_lq_metrics.append(None)
                except torch.cuda.OutOfMemoryError as e:
                    raise RuntimeError(
                        "Metric evaluation ran out of memory; no complete benchmark result was produced"
                    ) from e

            prompt_filename = string_to_filename(prompt)[:25]
            reversed_prompt = prompt[::-1]
            hash_suffix = hashlib.md5(reversed_prompt.encode()).hexdigest()[:5]
            artifacts = {
                "image": {"type": "image", "value": image},
                "video": {"type": "video", "value": video_pil},
            }
            for i, (artifact_type, artifact_value) in enumerate(validation_artifacts):
                artifacts.update(
                    {f"artifact_{i}": {"type": artifact_type, "value": artifact_value}}
                )
            logger.debug(
                f"Validation artifacts on process {accelerator.process_index}: {list(artifacts.keys())}",
                main_process_only=False,
            )
            for key, value in list(artifacts.items()):
                artifact_type = value["type"]
                artifact_value = value["value"]
                if artifact_type not in ["image", "video"] or artifact_value is None:
                    continue
                base_path = self.args.output_dir / "validation_res" / f"Step-{step}"
                subfolder = "validation" if key.startswith("artifact_") else "origin"
                if subfolder == "origin" and ref_video is not None:
                    if artifact_type == "video":
                        artifact_value = crop_padded_video(artifact_value, ref_video)
                    elif artifact_type == "image":
                        _, _, target_h, target_w = ref_video.shape
                        artifact_value = artifact_value.crop((0, 0, target_w, target_h))
                is_single_frame = (
                    artifact_type == "video"
                    and isinstance(artifact_value, (list, tuple))
                    and (len(artifact_value) == 1)
                    or artifact_type == "image"
                )
                extension = "png" if is_single_frame else "mp4"
                save_path = base_path / subfolder
                save_path.mkdir(parents=True, exist_ok=True)
                filename = f"{accelerator.process_index}-{name_file}-{prompt_filename}-{hash_suffix}.{extension}"
                filename = str(save_path / filename)
                if artifact_type == "image":
                    logger.debug(f"Saving image to {filename}")
                    artifact_value.save(filename)
                    artifact_value = wandb.Image(filename)
                elif artifact_type == "video":
                    if len(artifact_value) == 1:
                        logger.debug(f"Saving single-frame as image to {filename}")
                        frame = artifact_value[0]
                        if not isinstance(frame, Image.Image):
                            frame = Image.fromarray(np.array(frame))
                        frame.save(filename)
                        artifact_value = wandb.Image(filename)
                    else:
                        logger.debug(f"Saving video to {filename}")
                        export_to_video(
                            artifact_value,
                            filename,
                            fps=self.args.gen_fps,
                            macro_block_size=None,
                        )
                        if self.args.log_wandb_videos:
                            artifact_value = wandb.Video(
                                filename, caption=prompt, format="mp4"
                            )
                        else:
                            artifact_value = filename
                all_processes_artifacts.append(artifact_value)
        all_artifacts = gather_object(all_processes_artifacts)
        all_metrics = gather_object(all_processes_metrics)
        all_lq_metrics = gather_object(all_processes_lq_metrics)
        if accelerator.is_main_process:
            if self.eval_metric_list is not None:
                metric_names = all_metrics[0].keys()
                averaged_metrics = {
                    name: round(np.mean([m[name] for m in all_metrics]), 4)
                    for name in metric_names
                }
                metrics_logs = {}
                for k, v in averaged_metrics.items():
                    metrics_logs[k] = v
                logger.info(f"Validation metrics: {json.dumps(metrics_logs, indent=4)}")
                accelerator.log(metrics_logs, step=step)
                self._append_validation_metrics_log(metrics_logs, step)
                if self.args.val_only:
                    record = {
                        "dataset": Path(self.args.validation_dir).name,
                        "method": "MetaVSR-2B"
                        if self.args.enable_canny
                        else "DOVE-2B-author-trained",
                        "num_clips": len(all_metrics),
                        "metrics": metrics_logs,
                        "per_clip": per_clip_metrics,
                        "protocol": "pyiqa-default-rgb-input-clip-mean-v1",
                        "config": self.args.model_dump(mode="json"),
                    }
                    (Path(self.args.output_dir) / "metrics.json").write_text(
                        json.dumps(record, indent=2) + "\n"
                    )
                lq_valid = [m for m in all_lq_metrics if m is not None]
                if lq_valid:
                    lq_logs = {
                        name: round(np.mean([m[name] for m in lq_valid]), 4)
                        for name in metric_names
                    }
                    logger.info(
                        f"Validation LQ (resized) vs GT metrics: {json.dumps(lq_logs, indent=4)}"
                    )
                    accelerator.log(
                        {f"lq/{k}": v for k, v in lq_logs.items()}, step=step
                    )
                    self._append_lq_metrics_log(lq_logs, step)
            tracker_key = "validation"
            for tracker in accelerator.trackers:
                if tracker.name == "wandb":
                    image_artifacts = [
                        artifact
                        for artifact in all_artifacts
                        if isinstance(artifact, wandb.Image)
                    ]
                    payload = {tracker_key: {"images": image_artifacts}}
                    if self.args.log_wandb_videos:
                        video_artifacts = [
                            artifact
                            for artifact in all_artifacts
                            if isinstance(artifact, wandb.Video)
                        ]
                        payload[tracker_key]["videos"] = video_artifacts
                    tracker.log(payload, step=step)
        if self.state.using_deepspeed:
            del pipe
            self.__move_components_to_cpu(unload_list=self.UNLOAD_LIST)
        else:
            pipe.remove_all_hooks()
            del pipe
            self.__move_components_to_device(
                dtype=self.state.weight_dtype, ignore_list=self.UNLOAD_LIST
            )
            self.components.transformer.to(
                self.accelerator.device, dtype=self.state.weight_dtype
            )
            cast_training_params([self.components.transformer], dtype=torch.float32)
        for _name, (dev, dt) in pre_val_placement.items():
            _mod = getattr(self.components, _name, None)
            if _mod is not None:
                try:
                    _mod.to(dev, dtype=dt)
                except Exception:
                    pass
        free_memory()
        accelerator.wait_for_everyone()
        memory_statistics = get_memory_statistics()
        logger.info(
            f"Memory after validation end: {json.dumps(memory_statistics, indent=4)}"
        )
        torch.cuda.reset_peak_memory_stats(accelerator.device)
        torch.set_grad_enabled(True)
        self.components.transformer.train()

    def fit(self):
        self.check_setting()
        self.prepare_models()
        if self.args.val_only:
            if self.args.resume_from_checkpoint is not None:
                raise ValueError(
                    "Export the checkpoint first, then pass the exported pipeline as model_path"
                )
            if self.accelerator.num_processes != 1:
                raise ValueError(
                    "Standalone validation uses one process; split datasets across jobs"
                )
            self.components.transformer.requires_grad_(False)
            self.prepare_for_validation()
            self.prepare_trackers()
            self.validate(0)
            self.accelerator.end_training()
            return
        self.prepare_dataset()
        self.prepare_trainable_parameters()
        self.prepare_optimizer()
        self.prepare_for_training()
        if self.args.do_validation:
            self.prepare_for_validation()
        self.prepare_trackers()
        self.train()

    def collate_fn(self, examples: List[Dict[str, Any]]):
        raise NotImplementedError

    def load_components(self) -> Components:
        raise NotImplementedError

    def initialize_pipeline(self) -> DiffusionPipeline:
        raise NotImplementedError

    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode_text(self, text: str) -> torch.Tensor:
        raise NotImplementedError

    def compute_loss(self, batch) -> torch.Tensor:
        raise NotImplementedError

    def pad_latent_frames_to_patch_size_t(
        self, latent: torch.Tensor, patch_size_t: int | None
    ) -> tuple[torch.Tensor, int]:
        """
        Pad latent frames by repeating the first frame so that F % patch_size_t == 0.

        Expected latent shape: [B, C, F, H, W]
        Returns: (padded_latent, ncopy)
        """
        if patch_size_t is None:
            return (latent, 0)
        ncopy = int(latent.shape[2] % patch_size_t)
        if ncopy == 0:
            return (latent, 0)
        first_frame = latent[:, :, :1, :, :]
        latent = torch.cat([first_frame.repeat(1, 1, ncopy, 1, 1), latent], dim=2)
        return (latent, ncopy)

    def validation_step(self) -> List[Tuple[str, Image.Image | List[Image.Image]]]:
        raise NotImplementedError

    def __get_training_dtype(self) -> torch.dtype:
        if self.args.mixed_precision == "no":
            return _DTYPE_MAP["fp32"]
        elif self.args.mixed_precision == "fp16":
            return _DTYPE_MAP["fp16"]
        elif self.args.mixed_precision == "bf16":
            return _DTYPE_MAP["bf16"]
        else:
            raise ValueError(f"Invalid mixed precision: {self.args.mixed_precision}")

    def __move_components_to_device(self, dtype, ignore_list: List[str] = []):
        ignore_list = set(ignore_list)
        components = self.components.model_dump()
        for name, component in components.items():
            if not isinstance(component, type) and hasattr(component, "to"):
                if name not in ignore_list:
                    setattr(
                        self.components,
                        name,
                        component.to(self.accelerator.device, dtype=dtype),
                    )

    def __move_components_to_cpu(self, unload_list: List[str] = []):
        unload_list = set(unload_list)
        components = self.components.model_dump()
        for name, component in components.items():
            if not isinstance(component, type) and hasattr(component, "to"):
                if name in unload_list:
                    setattr(self.components, name, component.to("cpu"))

    def __maybe_save_checkpoint(self, global_step: int, must_save: bool = False):
        if (
            self.accelerator.distributed_type == DistributedType.DEEPSPEED
            or self.accelerator.is_main_process
        ):
            if must_save or global_step % self.args.checkpointing_steps == 0:
                save_path = get_intermediate_ckpt_path(
                    checkpointing_limit=self.args.checkpointing_limit,
                    step=global_step,
                    output_dir=self.args.output_dir,
                )
                self.accelerator.save_state(save_path, safe_serialization=True)

    def _append_validation_metrics_log(
        self, metrics: Dict[str, Any], step: int
    ) -> None:
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = output_dir / "wandb_validation_metrics.txt"
        record = {"step": step, "metrics": metrics}
        with open(log_path, "a", encoding="utf-8") as f:
            timestamp = datetime.now().isoformat(sep=" ", timespec="seconds")
            f.write(f"timestamp: {timestamp}\n")
            f.write(json.dumps(record, ensure_ascii=True, default=str, indent=2))
            f.write("\n")
            f.write("-" * 80)
            f.write("\n\n")

    def _append_lq_metrics_log(self, metrics: Dict[str, Any], step: int) -> None:
        """Log GT vs. training-resized LQ (same preprocess as validation input)."""
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = output_dir / "lq_metrics.txt"
        record = {
            "step": step,
            "metrics": metrics,
            "note": "pred = resized LQ video (validation preprocess), ref = GT (same as validation)",
        }
        with open(log_path, "a", encoding="utf-8") as f:
            timestamp = datetime.now().isoformat(sep=" ", timespec="seconds")
            f.write(f"timestamp: {timestamp}\n")
            f.write(json.dumps(record, ensure_ascii=True, default=str, indent=2))
            f.write("\n")
            f.write("-" * 80)
            f.write("\n\n")

    def save_args_and_state(self):
        output_path = Path(self.args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        save_dict = {
            "args": {k: str(v) for k, v in vars(self.args).items()},
            "state": {k: str(v) for k, v in vars(self.state).items()},
        }
        import yaml

        with open(output_path / "args.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(save_dict, f, sort_keys=False)
        ds_config = getattr(
            self.accelerator.state.deepspeed_plugin, "deepspeed_config", None
        )
        if ds_config is not None:
            config_path = output_path / "deepspeed_config.json"
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(ds_config, f, indent=2)

    def save_trainable_param_status(self):
        param_status = {}
        for name, param in self.components.transformer.named_parameters():
            param_status[name] = "trainable" if param.requires_grad else "frozen"
        output_path = Path(self.args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        save_path = output_path / "trainable_params.json"
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(param_status, f, indent=2)
        print(f"Saved parameter trainability info to {save_path}")
