# Image and video loading adapted from the DOVE datasets (https://github.com/zhengchen1999/DOVE/tree/main/finetune/datasets).
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Tuple
import torch
import torch.nn.functional as F
from accelerate.logging import get_logger
from safetensors.torch import load_file, save_file
from torch.utils.data import Dataset
from torchvision import transforms
from compressor.compressor_v2 import CannyParams, get_edge_with_augmentation
from finetune.constants import LOG_LEVEL, LOG_NAME
from finetune.data_modules.degradation import (
    RandomBlur,
    RandomResize,
    RandomNoise,
    RandomJPEGCompression,
    RandomVideoCompression,
    DegradationsWithShuffle,
)
from finetune.data_modules.utils import (
    read_video_frames,
    random_crop_frames,
    paired_random_crop_video,
    read_video_or_image,
)
from .utils import load_prompts, load_videos_with_root
import yaml
import math
import numpy as np
import random

if TYPE_CHECKING:
    from finetune.trainer import Trainer
import decord

decord.bridge.set_bridge("torch")
logger = get_logger(LOG_NAME, LOG_LEVEL)


class SkipSampleError(Exception):
    """Raised when LQ size does not meet the current schedule; __getitem__ will retry with another sample."""

    pass


class RealSRDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        max_num_frames: int,
        height: int,
        width: int,
        video_column: str = None,
        image_data_root: str = None,
        image_column: str = None,
        caption_column: str = None,
        device: torch.device = None,
        trainer: "Trainer" = None,
        prompt_cache: str = "prompt_embeddings",
        sr_scale: int = 4,
        *args,
        **kwargs,
    ) -> None:
        super().__init__()
        self.sr_scale = sr_scale
        data_root = Path(data_root)
        self.videos = load_videos_with_root(video_column, data_root)
        self.images = load_videos_with_root(image_column, image_data_root)
        if not self.videos or not self.images:
            raise ValueError("Training requires nonempty HQ-VSR and image manifests")
        if len(self.images) > len(self.videos):
            repeat_times = math.ceil(len(self.images) / len(self.videos))
            self.videos = (self.videos * repeat_times)[: len(self.images)]
        else:
            repeat_times = math.ceil(len(self.videos) / len(self.images))
            self.images = (self.images * repeat_times)[: len(self.videos)]
        if caption_column is None:
            self.prompts = [""] * len(self.videos)
        else:
            self.prompts = load_prompts(caption_column)
        self.prompt_cache = prompt_cache
        self.device = device
        self.encode_video = trainer.encode_video
        self.encode_text = trainer.encode_text
        self.trainer = trainer
        self.is_cache = trainer.args.is_cache
        self.is_latent = False
        self.crop_mode = trainer.args.crop_mode
        empty_prompt_dir = (
            self.trainer.args.data_root
            / "cache"
            / self.prompt_cache
            / "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.safetensors"
        )
        if trainer.args.empty_prompt and empty_prompt_dir.exists():
            self.empty_prompt = load_file(empty_prompt_dir)["prompt_embedding"]
        else:
            self.empty_prompt = None
        self.max_num_frames = max_num_frames
        self.height = height
        self.width = width
        self.__frame_transform = transforms.Compose(
            [transforms.Lambda(lambda x: x / 255.0 * 2.0 - 1.0)]
        )
        with open(trainer.args.degradation_config, "r") as f:
            self.opt = yaml.safe_load(f)
        self.init_degradtion(self.opt)
        if "youhq" in str(trainer.args.video_column).lower():
            self.inter_frames = min(self.max_num_frames + 10, 30)
        else:
            self.inter_frames = self.max_num_frames + 10
        self.inter_height = math.ceil(self.height * 1.5 / 16) * 16
        self.inter_width = math.ceil(self.width * 1.5 / 16) * 16
        self.enable_canny = trainer.args.enable_canny
        self.canny_threshold1 = trainer.args.canny_threshold1
        self.canny_threshold2 = trainer.args.canny_threshold2
        self.canny_kernel_size = trainer.args.canny_kernel_size
        self.canny_sigma = trainer.args.canny_sigma
        self.canny_merge_method = trainer.args.canny_merge_method
        if any((not path.is_file() for path in self.videos)):
            raise ValueError(
                f"Some video files were not found. Please ensure that all video files exist in the dataset directory. Missing file: {next((path for path in self.videos if not path.is_file()))}"
            )
        if len(self.videos) != len(self.prompts):
            raise ValueError(
                f"Expected length of prompts and videos to be the same but found len(self.prompts)={len(self.prompts)!r} and len(self.videos)={len(self.videos)!r}. Please ensure that the number of caption prompts and videos match in your dataset."
            )

    def _get_current_resolution(self) -> Tuple[int, int, int]:
        """Return (max_num_frames, height, width) for video at this step."""
        if getattr(self.trainer.args, "video_resolution_schedule", None):
            return (
                self.trainer.state.train_frames,
                self.trainer.state.train_height,
                self.trainer.state.train_width,
            )
        return (self.max_num_frames, self.height, self.width)

    def _get_current_image_resolution(self) -> Tuple[int, int, int]:
        """Return (1, height, width) for image at this step."""
        if getattr(self.trainer.args, "image_resolution_schedule", None):
            return (
                self.trainer.state.image_frames,
                self.trainer.state.image_height,
                self.trainer.state.image_width,
            )
        _, h, w = self._get_current_resolution()
        return (1, h, w)

    def _align_hq_frames_spatial_step(
        self, frames: List[np.ndarray]
    ) -> List[np.ndarray]:
        """Top-left crop so H,W are multiples of lcm(sr_scale, 16) before degradation (SR + VAE-friendly)."""
        step = math.lcm(int(self.sr_scale), 16)
        h, w, _ = frames[0].shape
        h_new = h // step * step
        w_new = w // step * step
        if h_new == 0 or w_new == 0:
            raise SkipSampleError(
                f"HQ spatial {h}x{w} too small for alignment step {step}"
            )
        if h_new == h and w_new == w:
            return frames
        return [f[:h_new, :w_new, :].copy() for f in frames]

    def __len__(self) -> int:
        return len(self.videos)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if isinstance(index, list):
            return index
        max_retries = 20
        for attempt in range(max_retries):
            idx = index if attempt == 0 else random.randint(0, len(self) - 1)
            prompt = self.prompts[idx]
            is_empty_propmt = random.random() < self.trainer.args.empty_ratio
            if is_empty_propmt:
                prompt = ""
            video = self.videos[idx]
            image_path = self.images[idx]
            try:
                vid_lq_resize, vid_hq, vid_edge = self.preprocess_image_video(
                    video, "video"
                )
            except SkipSampleError:
                continue
            try:
                img_lq_resize, img_hq, img_edge = self.preprocess_image_video(
                    image_path, "image"
                )
            except SkipSampleError:
                continue
            break
        else:
            raise RuntimeError(
                f"__getitem__: LQ size invalid for {max_retries} attempts; check data or schedule"
            )
        cache_dir = self.trainer.args.data_root / "cache"
        prompt_embeddings_dir = cache_dir / self.prompt_cache
        prompt_embeddings_dir.mkdir(parents=True, exist_ok=True)
        prompt_hash = str(hashlib.sha256(prompt.encode()).hexdigest())
        prompt_embedding_path = prompt_embeddings_dir / (prompt_hash + ".safetensors")
        if self.empty_prompt is not None:
            prompt_embedding = self.empty_prompt
        elif prompt_embedding_path.exists():
            prompt_embedding = load_file(prompt_embedding_path)["prompt_embedding"]
            logger.debug(
                f"process {self.trainer.accelerator.process_index}: Loaded prompt embedding from {prompt_embedding_path}",
                main_process_only=False,
            )
        else:
            prompt_embedding = self.encode_text(prompt)[0].to("cpu")
            if self.is_cache:
                save_file(
                    {"prompt_embedding": prompt_embedding.to("cpu")},
                    prompt_embedding_path,
                )
                logger.info(
                    f"Saved prompt embedding to {prompt_embedding_path}",
                    main_process_only=False,
                )
        encoded_hq_video = None
        encoded_lq_video = None
        return {
            "prompt": prompt,
            "hq_video": vid_hq[0],
            "lq_video": vid_lq_resize[0],
            "hq_image": img_hq[0],
            "lq_image": img_lq_resize[0],
            "metadata_edges": vid_edge[0] if vid_edge is not None else None,
            "meta_image_edge": img_edge[0] if img_edge is not None else None,
            "prompt_embedding": prompt_embedding,
            "encoded_hq_video": encoded_hq_video,
            "encoded_lq_video": encoded_lq_video,
            "video_metadata": {
                "num_frames": vid_hq.shape[2],
                "height": vid_hq.shape[3],
                "width": vid_hq.shape[4],
            },
            "encoded_video_metadata": {
                "num_frames": encoded_hq_video.shape[1],
                "height": encoded_hq_video.shape[2],
                "width": encoded_hq_video.shape[3],
            }
            if encoded_hq_video is not None
            else None,
        }

    def preprocess_image_video(self, item_path: Path, mode: str):
        """Post-processing wrapper: preprocess → interpolate LQ → transform → reshape to [B, C, F, H, W]."""
        item_hq_frames, item_lq_frames, edge_maps = self.preprocess(item_path, mode)
        H_, W_ = (item_hq_frames.shape[2], item_hq_frames.shape[3])
        item_lq_frames_resize = F.interpolate(
            item_lq_frames, size=(H_, W_), mode="bilinear", align_corners=False
        )
        item_hq_frames = self.video_transform(item_hq_frames)
        item_hq_frames = item_hq_frames.unsqueeze(0)
        item_hq_frames = item_hq_frames.permute(0, 2, 1, 3, 4).contiguous()
        item_lq_frames_resize = self.video_transform(item_lq_frames_resize)
        item_lq_frames_resize = item_lq_frames_resize.unsqueeze(0)
        item_lq_frames_resize = item_lq_frames_resize.permute(
            0, 2, 1, 3, 4
        ).contiguous()
        if edge_maps is not None:
            edge_maps = self.video_transform(edge_maps)
            edge_maps = edge_maps.unsqueeze(0)
            edge_maps = edge_maps.permute(0, 2, 1, 3, 4).contiguous()
        return (item_lq_frames_resize, item_hq_frames, edge_maps)

    def preprocess(
        self, video_path: Path, mode: str = "video"
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.crop_mode == "random_crop":
            if mode == "image":
                max_num_frames, height, width = self._get_current_image_resolution()
            else:
                max_num_frames, height, width = self._get_current_resolution()
            if "youhq" in str(self.trainer.args.video_column).lower():
                inter_frames = min(max_num_frames + 10, 30)
            else:
                inter_frames = max_num_frames + 10
            inter_height = math.ceil(height * 1.5 / 16) * 16
            inter_width = math.ceil(width * 1.5 / 16) * 16
            target_h = int(height / self.sr_scale)
            target_w = int(width / self.sr_scale)
            if mode == "image":
                frame_list = read_video_or_image(video_path, 1)
                h_img, w_img = (frame_list[0].shape[0], frame_list[0].shape[1])
                if h_img < height or w_img < width:
                    need_h = max(height, h_img)
                    need_w = max(width, w_img)
                    frame_list = [
                        np.pad(
                            f,
                            ((0, need_h - h_img), (0, need_w - w_img), (0, 0)),
                            mode="edge",
                        )
                        for f in frame_list
                    ]
                crop_frame_list = random_crop_frames(
                    frame_list, 1, inter_height, inter_width
                )
            else:
                frame_list = read_video_frames(video_path, inter_frames)
                crop_frame_list = random_crop_frames(
                    frame_list, inter_frames, inter_height, inter_width
                )
            crop_frame_list = self._align_hq_frames_spatial_step(crop_frame_list)
            inter_H, interW, _ = crop_frame_list[0].shape
            inter_target_h = int(inter_H / self.sr_scale)
            inter_target_w = int(interW / self.sr_scale)
            if mode == "image":
                self.random_resize_3.params["target_size"] = (
                    inter_target_h,
                    inter_target_w,
                )
            elif isinstance(self.degradation_with_shuffle.degradations[0], list):
                self.degradation_with_shuffle.degradations[0][0].params[
                    "target_size"
                ] = (inter_target_h, inter_target_w)
            else:
                self.degradation_with_shuffle.degradations[1][0].params[
                    "target_size"
                ] = (inter_target_h, inter_target_w)
            input_dict = dict(lqs=crop_frame_list)
            deg_frame_list = self.degrade(input_dict, mode)["lqs"]
            h_lq, w_lq = (deg_frame_list[0].shape[0], deg_frame_list[0].shape[1])
            if h_lq < target_h or w_lq < target_w:
                raise SkipSampleError(
                    f"{mode.capitalize()} {video_path}: LQ size ({h_lq}x{w_lq}) < schedule crop ({target_h}x{target_w})"
                )
            if mode == "image":
                max_num_frames = 1
            hq_frame_list, lq_frame_list = paired_random_crop_video(
                crop_frame_list,
                deg_frame_list,
                max_num_frames,
                target_h,
                target_w,
                self.sr_scale,
                file_path=str(video_path),
            )
            hq_tensor_list = [self.to_tensor(f) for f in hq_frame_list]
            hq_video_tensor = torch.stack(hq_tensor_list, dim=0)
            if self.enable_canny:
                masked_edge_maps = get_edge_with_augmentation(
                    hq_frames=hq_frame_list,
                    lq_frames=lq_frame_list,
                    patch_size=20,
                    canny_params=CannyParams(
                        threshold1=self.canny_threshold1,
                        threshold2=self.canny_threshold2,
                        kernel_size=self.canny_kernel_size,
                        sigma=self.canny_sigma,
                    ),
                    probability=0.8,
                )
                hq_edge_maps = np.stack(masked_edge_maps, axis=0)[..., None]
                hq_edge_maps = torch.from_numpy(hq_edge_maps).float()
                hq_edge_maps = hq_edge_maps.permute(0, 3, 1, 2).contiguous()
            else:
                hq_edge_maps = None
            lq_tensor_list = [self.to_tensor(f) for f in lq_frame_list]
            lq_video_tensor = torch.stack(lq_tensor_list, dim=0)
            return (hq_video_tensor, lq_video_tensor, hq_edge_maps)
        else:
            raise NotImplementedError(f"Crop mode {self.crop_mode} not implemented")

    def video_transform(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Applies transformations to a video.

        Args:
            frames (torch.Tensor): A 4D tensor representing a video
                with shape [F, C, H, W] where:
                - F is number of frames
                - C is number of channels (3 for RGB)
                - H is height
                - W is width

        Returns:
            torch.Tensor: The transformed video tensor with the same shape as the input
        """
        return torch.stack([self.__frame_transform(f) for f in frames], dim=0)

    def init_degradtion(self, opt) -> None:
        self.random_blur_1 = RandomBlur(
            params=opt["degradation_1"]["random_blur"]["params"],
            keys=opt["degradation_1"]["random_blur"]["keys"],
        )
        self.random_resize_1 = RandomResize(
            params=opt["degradation_1"]["random_resize"]["params"],
            keys=opt["degradation_1"]["random_resize"]["keys"],
        )
        self.random_noise_1 = RandomNoise(
            params=opt["degradation_1"]["random_noise"]["params"],
            keys=opt["degradation_1"]["random_noise"]["keys"],
        )
        self.random_jpeg_1 = RandomJPEGCompression(
            params=opt["degradation_1"]["random_jpeg"]["params"],
            keys=opt["degradation_1"]["random_jpeg"]["keys"],
        )
        self.random_mpeg_1 = RandomVideoCompression(
            params=opt["degradation_1"]["random_mpeg"]["params"],
            keys=opt["degradation_1"]["random_mpeg"]["keys"],
        )
        self.random_blur_2 = RandomBlur(
            params=opt["degradation_2"]["random_blur"]["params"],
            keys=opt["degradation_2"]["random_blur"]["keys"],
        )
        self.random_resize_2 = RandomResize(
            params=opt["degradation_2"]["random_resize"]["params"],
            keys=opt["degradation_2"]["random_resize"]["keys"],
        )
        self.random_noise_2 = RandomNoise(
            params=opt["degradation_2"]["random_noise"]["params"],
            keys=opt["degradation_2"]["random_noise"]["keys"],
        )
        self.random_jpeg_2 = RandomJPEGCompression(
            params=opt["degradation_2"]["random_jpeg"]["params"],
            keys=opt["degradation_2"]["random_jpeg"]["keys"],
        )
        self.degradation_with_shuffle = DegradationsWithShuffle(
            degradations=opt["degradation_2"]["degradation_with_shuffle"][
                "degradations"
            ],
            keys=opt["degradation_2"]["degradation_with_shuffle"]["keys"],
        )
        self.random_resize_3 = RandomResize(
            params=opt["degradation_3"]["random_resize"]["params"],
            keys=opt["degradation_3"]["random_resize"]["keys"],
        )
        self.random_blur_3 = RandomBlur(
            params=opt["degradation_3"]["random_blur"]["params"],
            keys=opt["degradation_3"]["random_blur"]["keys"],
        )
        self.first_stage = [
            self.random_blur_1,
            self.random_resize_1,
            self.random_noise_1,
            self.random_jpeg_1,
        ]
        self.second_stage = [
            self.random_blur_2,
            self.random_resize_2,
            self.random_noise_2,
            self.random_jpeg_2,
        ]
        self.third_shuffle = [self.degradation_with_shuffle]
        self.third_stage = [self.random_resize_3, self.random_blur_3]

    def degrade(self, data, mode: str = "video"):
        """
        Apply degradation pipeline to input data.

        Args:
            data: dict containing frames to be processed (e.g., {'lqs': frame_list})
            mode: 'video' or 'image'. Images skip mpeg compression and use third_stage instead of third_shuffle.

        Returns:
            dict: processed data with degraded frames
        """
        for degradation in self.first_stage:
            data = degradation(data)
        if mode == "video":
            data = self.random_mpeg_1(data)
        for degradation in self.second_stage:
            data = degradation(data)
        if mode == "video":
            for degradation in self.third_shuffle:
                data = degradation(data)
        else:
            for degradation in self.third_stage:
                data = degradation(data)
        return data

    def to_tensor(self, frame):
        if isinstance(frame, np.ndarray):
            frame = torch.from_numpy(frame).float()
        else:
            frame = frame.float()
        if frame.ndim == 3 and frame.shape[-1] == 3:
            frame = frame.permute(2, 0, 1).contiguous()
        frame = torch.clamp(frame, 0.0, 255.0)
        return frame
