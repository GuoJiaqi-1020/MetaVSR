# Video loading and preprocessing adapted from DOVE (https://github.com/zhengchen1999/DOVE/blob/main/finetune/datasets/utils.py).
import logging
from pathlib import Path
from typing import List, Tuple

import cv2
import torch

import random
import numpy as np
from PIL import Image

# Must import after torch because this can sometimes lead to a nasty segmentation fault, or stack smashing error
# Very few bug reports but it happens. Look in decord Github issues for more relevant information.
import decord  # isort:skip

decord.bridge.set_bridge("torch")


##########  Canny Edge Detection  ##########


##########  loaders  ##########


def load_prompts(prompt_path: Path, *, keep_empty: bool = False) -> List[str]:
    with open(prompt_path, "r", encoding="utf-8") as file:
        return [line.strip() for line in file if keep_empty or line.strip()]


def load_videos(video_path: Path) -> List[Path]:
    with open(video_path, "r", encoding="utf-8") as file:
        return [
            video_path.parent / line.strip()
            for line in file.readlines()
            if len(line.strip()) > 0
        ]


def load_edge_videos(
    base_dir: Path = Path("datasets/test/Metadata"),
    compress_rate: None | float | str = None,
) -> List[Path]:
    # Prefer explicit ordered manifests: base_dir/<compress_rate>.txt
    # Example (trainer passes base_dir=/.../Metadata):
    #   compress_rate="Edge_masked"
    #   -> reads /.../Metadata/Edge_masked.txt
    rate_str = str(compress_rate)
    edge_txt = base_dir / (rate_str if rate_str.endswith(".txt") else f"{rate_str}.txt")
    if edge_txt.is_file():
        return load_videos(edge_txt)

    raise FileNotFoundError(f"Ordered metadata manifest not found: {edge_txt}")


def load_videos_with_root(video_path: Path, root_path: Path) -> List[Path]:
    with open(video_path, "r", encoding="utf-8") as file:
        return [
            root_path / line.strip()
            for line in file.readlines()
            if len(line.strip()) > 0
        ]


def load_images(image_path: Path) -> List[Path]:
    with open(image_path, "r", encoding="utf-8") as file:
        return [
            image_path.parent / line.strip()
            for line in file.readlines()
            if len(line.strip()) > 0
        ]


##########  preprocessors  ##########


def preprocess_video_with_resize(
    video_path: Path | str,
    max_num_frames: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """
    Loads and resizes a single video.

    The function processes the video through these steps:
      1. If video frame count > max_num_frames, downsample frames evenly
      2. If video dimensions don't match (height, width), resize frames

    Args:
        video_path: Path to the video file.
        max_num_frames: Maximum number of frames to keep.
        height: Target height for resizing.
        width: Target width for resizing.

    Returns:
        A torch.Tensor with shape [F, C, H, W] where:
          F = number of frames
          C = number of channels (3 for RGB)
          H = height
          W = width
    """
    if isinstance(video_path, str):
        video_path = Path(video_path)
    video_reader = decord.VideoReader(
        uri=video_path.as_posix(), width=width, height=height
    )
    video_num_frames = len(video_reader)
    if video_num_frames < max_num_frames:
        # Get all frames first
        frames = video_reader.get_batch(list(range(video_num_frames)))
        # Repeat the last frame until we reach max_num_frames
        last_frame = frames[-1:]
        num_repeats = max_num_frames - video_num_frames
        repeated_frames = last_frame.repeat(num_repeats, 1, 1, 1)
        frames = torch.cat([frames, repeated_frames], dim=0)
        return frames.float().permute(0, 3, 1, 2).contiguous()
    else:
        indices = list(range(0, video_num_frames, video_num_frames // max_num_frames))
        frames = video_reader.get_batch(indices)
        frames = frames[:max_num_frames].float()
        frames = frames.permute(0, 3, 1, 2).contiguous()
        return frames


def preprocess_video_match(
    video_path: Path | str | torch.Tensor,
    is_match: bool = False,
    target_height: int = None,
    target_width: int = None,
    *,
    expected_frames: int | None = None,
) -> torch.Tensor:
    """
    Loads a single video.

    Args:
        video_path: Path to the video file.
    Returns:
        A torch.Tensor with shape [F, C, H, W] where:
          F = number of frames
          C = number of channels (3 for RGB)
          H = height
          W = width
    """
    # Allow passing an already-loaded tensor to skip IO.
    if isinstance(video_path, torch.Tensor):
        frames = video_path
        if frames.dim() != 4:
            raise ValueError(
                f"Expected a 4D tensor [F, C/H, H, W/C], got shape {frames.shape}"
            )
        # Normalize to channels-last for downstream padding logic
        if frames.shape[-1] in (1, 3):  # Already [F, H, W, C]
            pass
        elif frames.shape[1] in (1, 3):  # [F, C, H, W] -> [F, H, W, C]
            frames = frames.permute(0, 2, 3, 1).contiguous()
        else:
            raise ValueError(
                f"Cannot infer channels dimension for tensor shape {frames.shape}"
            )
        F, H, W, C = frames.shape
    else:
        if isinstance(video_path, str):
            video_path = Path(video_path)
        suffix = video_path.suffix.lower()
        if suffix in (".jpg", ".jpeg", ".png"):
            # Single image: load and treat as one-frame video [1, H, W, C]
            img = cv2.imread(video_path.as_posix())
            if img is None:
                raise ValueError(f"Failed to load image: {video_path}")
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frames = torch.from_numpy(img_rgb).unsqueeze(0).contiguous()  # [1, H, W, C]
            F, H, W, C = frames.shape
        else:
            video_reader = decord.VideoReader(uri=video_path.as_posix())
            video_num_frames = len(video_reader)
            frames = video_reader.get_batch(list(range(video_num_frames)))
            F, H, W, C = frames.shape
    if expected_frames is not None and F != expected_frames:
        source = "Input tensor" if isinstance(video_path, torch.Tensor) else video_path
        raise ValueError(
            f"{source} has {F} frames; expected {expected_frames} to match the reference"
        )
    if target_height is not None and target_width is not None:
        frames_nchw = frames.permute(0, 3, 1, 2).contiguous()
        frames_nchw = torch.nn.functional.interpolate(
            frames_nchw.float(),
            size=(target_height, target_width),
            mode="bilinear",
            align_corners=False,
        )

        frames = frames_nchw.permute(0, 2, 3, 1).contiguous()
        H, W = frames.shape[1], frames.shape[2]
    if is_match:
        # Pad only the tail. The receiver crops predictions to the original reference length.
        remainder = (F - 1) % 8
        if remainder != 0:
            last_frame = frames[-1:]
            num_repeats = 8 - remainder
            repeated_frames = last_frame.repeat(num_repeats, 1, 1, 1)
            frames = torch.cat([frames, repeated_frames], dim=0)

        pad_h = (16 - H % 16) % 16
        pad_w = (16 - W % 16) % 16
        if pad_h > 0 or pad_w > 0:
            # pad = (w_left, w_right, h_top, h_bottom)
            frames = torch.nn.functional.pad(
                frames, pad=(0, 0, 0, pad_w, 0, pad_h)
            )  # pad right and bottom

    # to F, C, H, W // 0 ~ 255
    return frames.float().permute(0, 3, 1, 2).contiguous()


def random_crop(video_path, frame_size=25, height=256, width=256):
    """
    Returns:
        torch.Tensor: Video tensor with shape [F, C, H, W] where:
            F = number of frames
            C = number of channels (3 for RGB)
            H = height
            W = width
    """
    if isinstance(video_path, str):
        video_path = Path(video_path)
    video_reader = decord.VideoReader(uri=video_path.as_posix())
    # [F, H, W, C]
    frames = video_reader.get_batch(list(range(len(video_reader))))
    F, H, W, C = frames.shape
    if F < frame_size:
        logging.warning(
            f"Video {video_path} has only {F} frames, less than the required {frame_size} frames."
        )
        last_frame = frames[-1:]  # shape: [1, H, W, C]
        num_repeats = frame_size - F
        repeated_frames = last_frame.repeat(num_repeats, 1, 1, 1)
        frames = torch.cat([frames, repeated_frames], dim=0)
        F = frame_size  # update F
    beg_frame = random.randint(0, F - frame_size)
    top = random.randint(0, H - height)
    left = random.randint(0, W - width)
    # crop size: [frame_size, height, width, 3]
    cropped = frames[
        beg_frame : beg_frame + frame_size, top : top + height, left : left + width, :
    ]
    return cropped.float().permute(0, 3, 1, 2).contiguous()  # [F, C, H, W]


def crop_padded_video(artifact_value, ref_video):
    F, _, target_h, target_w = ref_video.shape

    artifact_value = artifact_value[:F]

    cropped_imgs = []
    for img in artifact_value:
        cropped = img.crop((0, 0, target_w, target_h))  # (left, upper, right, lower)
        cropped_imgs.append(cropped)

    return cropped_imgs


def read_video_frames(video_path, frame_size):
    """
    Read video and pad frames if necessary.
    Returns:
        list of np.ndarray: Each frame is [H, W, C], dtype=uint8
    """
    if isinstance(video_path, str):
        video_path = Path(video_path)
    video_reader = decord.VideoReader(video_path.as_posix())

    # Get all frames as numpy array [F, H, W, C]
    frames = video_reader.get_batch(list(range(len(video_reader)))).numpy()
    F, H, W, C = frames.shape

    if F < frame_size:
        logging.warning(
            f"Video {video_path} has only {F} frames, less than required {frame_size}. Padding with last frame."
        )
        last_frame = frames[-1:]  # shape: [1, H, W, C]
        repeated_frames = np.repeat(last_frame, frame_size - F, axis=0)
        frames = np.concatenate([frames, repeated_frames], axis=0)

    return [frame for frame in frames]  # list of [H, W, C]


def read_video_or_image(input_path, frame_size):
    """
    Read frames from a video file or a single image.

    Args:
        input_path (str or Path): Path to a video or image file.
        frame_size (int, optional): Desired number of frames. If fewer, pad with the last frame.

    Returns:
        list of np.ndarray: Each frame is [H, W, C], dtype=uint8
    """
    if isinstance(input_path, str):
        input_path = Path(input_path)

    if input_path.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]:
        # Read from video
        video_reader = decord.VideoReader(str(input_path))
        frames = video_reader.get_batch(list(range(len(video_reader)))).numpy()
        frame_list = [frame for frame in frames]
    elif input_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]:
        # Read from single image; ensure landscape (H >= W → rotate so W >= H is never the case;
        # we want "lying down" orientation, i.e. H > W after transpose if needed)
        img = Image.open(input_path).convert("RGB")
        frame_np = np.array(img, dtype=np.uint8)
        h, w = frame_np.shape[:2]
        if w > h:
            frame_np = np.transpose(frame_np, (1, 0, 2))
        frame_list = [frame_np]
    else:
        raise ValueError(f"Unsupported file type: {input_path.suffix}")

    return frame_list  # [F, H, W, C] uint8


def random_crop_frames(frames, frame_size=25, height=256, width=256):
    """
    Randomly crop video frames.

    Args:
        frames (list of np.ndarray): List of frames, each of shape [H, W, C], dtype=uint8
        frame_size (int): Number of frames to crop in temporal dimension
        height (int): Crop height
        width (int): Crop width

    Returns:
        list of np.ndarray: Cropped frames of shape [H, W, C], dtype=uint8
    """
    F = len(frames)
    H, W, C = frames[0].shape
    beg_frame = random.randint(0, F - frame_size)
    top = random.randint(0, H - height) if H > height else 0
    left = random.randint(0, W - width) if W > width else 0
    _h = min(height, H)
    _w = min(width, W)

    if _h % 4 != 0:
        _h = _h - (_h % 4)
    if _w % 4 != 0:
        _w = _w - (_w % 4)

    cropped = [
        frame[top : top + _h, left : left + _w, :]
        for frame in frames[beg_frame : beg_frame + frame_size]
    ]
    return cropped  # list of [H, W, C] uint8


def paired_random_crop_video(
    hq_frames: List[np.ndarray],
    lq_frames: List[np.ndarray],
    num_frames: int,
    lq_crop_h: int,
    lq_crop_w: int,
    scale: int,
    file_path: str = None,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Paired random crop for video frames. Ensures alignment between HQ and LQ frames.

    Args:
        hq_frames (list[np.ndarray]): HQ frames, each of shape [H_gt, W_gt, C], value in [0, 255]
        lq_frames (list[np.ndarray]): LQ frames, each of shape [H_lq, W_lq, C]
        num_frames (int): Number of frames to crop in the temporal dimension.
        lq_crop_h (int): Spatial crop height on LQ.
        lq_crop_w (int): Spatial crop width on LQ.
        scale (int): Scale factor between LQ and HQ

    Returns:
        Tuple[List[np.ndarray], List[np.ndarray]]: Cropped HQ and LQ frames (aligned), each a list of [H, W, C]
    """
    assert len(hq_frames) == len(lq_frames), "HQ and LQ must have same number of frames"
    assert len(hq_frames) >= num_frames, "Not enough frames for temporal crop"

    h_lq, w_lq, _ = lq_frames[0].shape
    h_hq, w_hq, _ = hq_frames[0].shape

    # Check spatial scale match
    assert h_hq == h_lq * scale and w_hq == w_lq * scale, (
        f"File [{file_path}]: Spatial size mismatch: HQ ({h_hq}, {w_hq}) vs LQ ({h_lq}, {w_lq}) with scale {scale}"
    )

    # Check spatial crop size
    assert h_lq >= lq_crop_h and w_lq >= lq_crop_w, (
        f"File [{file_path}]: LQ crop size too large"
    )

    # Randomly sample spatial crop location on LQ
    top = random.randint(0, h_lq - lq_crop_h)
    left = random.randint(0, w_lq - lq_crop_w)
    top_hq, left_hq = top * scale, left * scale
    hq_crop_h, hq_crop_w = lq_crop_h * scale, lq_crop_w * scale

    # Randomly sample temporal index
    start_idx = random.randint(0, len(hq_frames) - num_frames)

    # Crop frames
    cropped_hq = [
        f[top_hq : top_hq + hq_crop_h, left_hq : left_hq + hq_crop_w, :]
        for f in hq_frames[start_idx : start_idx + num_frames]
    ]
    cropped_lq = [
        f[top : top + lq_crop_h, left : left + lq_crop_w, :]
        for f in lq_frames[start_idx : start_idx + num_frames]
    ]

    return cropped_hq, cropped_lq
