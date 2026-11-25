"""Fixed-pad spatial tiling and overlap blending for full-resolution validation."""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn.functional as F


def fixed_count_windows_1d(length: int, tile: int) -> Tuple[List[int], int]:
    """
    Build fixed-size window starts using count-first strategy.
    n = ceil(length / tile), then infer integer stride from (length - tile) / (n - 1).
    Returns (starts, overlap).
    """
    t = max(1, min(tile, length))
    n = max(1, int(math.ceil(float(length) / float(t))))
    if n <= 1:
        return [0], 0

    stride = int(round(float(length - t) / float(n - 1)))
    stride = max(1, stride)
    starts = [i * stride for i in range(n)]
    return starts, max(0, t - stride)


def fixed_pad_tile_windows(
    H: int, W: int, tile_h: int, tile_w: int
) -> Tuple[List[Tuple[int, int]], int, int, int, int]:
    """
    Return window top-left starts [(y0, x0), ...], overlaps (ov_h, ov_w), and grid counts
    (n_y, n_x) = (len(ys), len(xs)). n_y==1 or n_x==1 means only one strip along that axis.
    """
    ys, ov_h = fixed_count_windows_1d(H, tile_h)
    xs, ov_w = fixed_count_windows_1d(W, tile_w)
    starts: List[Tuple[int, int]] = []
    for y0 in ys:
        for x0 in xs:
            starts.append((y0, x0))
    return starts, ov_h, ov_w, len(ys), len(xs)


def crop_with_zero_pad_2d(
    x: torch.Tensor, y0: int, x0: int, out_h: int, out_w: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Crop [F,C,H,W] at (y0,x0) with fixed output size (out_h,out_w). Out-of-bound area is zero padded.
    Returns:
      - cropped tensor [F,C,out_h,out_w]
      - valid mask [1,1,out_h,out_w] in {0,1}
    """
    _, _, H, W = x.shape
    out = x.new_zeros((x.shape[0], x.shape[1], out_h, out_w))
    mask = x.new_zeros((1, 1, out_h, out_w))

    src_y0 = max(0, y0)
    src_x0 = max(0, x0)
    src_y1 = min(H, y0 + out_h)
    src_x1 = min(W, x0 + out_w)
    if src_y1 <= src_y0 or src_x1 <= src_x0:
        return out, mask

    dst_y0 = src_y0 - y0
    dst_x0 = src_x0 - x0
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    out[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = x[:, :, src_y0:src_y1, src_x0:src_x1]
    mask[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = 1.0
    return out, mask


def feather_weight_1d(
    length: int, overlap: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """1D weights in [0,1], tapering to 0 near both ends within `overlap` pixels."""
    w = torch.ones(length, device=device, dtype=dtype)
    o = max(0, min(overlap, length // 2))
    if o > 0:
        for i in range(o):
            v = float(i + 1) / float(o + 1)
            w[i] = torch.minimum(w[i], torch.tensor(v, device=device, dtype=dtype))
            w[length - 1 - i] = torch.minimum(
                w[length - 1 - i], torch.tensor(v, device=device, dtype=dtype)
            )
    return w


def feather_weight_2d(
    h: int,
    w: int,
    overlap_y: int,
    overlap_x: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """2D weight in [0,1], separable taper along vertical (overlap_y) and horizontal (overlap_x).

    Use overlap_y=0 when there is no vertical tiling (single strip), so top/bottom are not
    unnecessarily down-weighted; same for overlap_x.
    """
    wy = feather_weight_1d(h, overlap_y, device, dtype)
    wx = feather_weight_1d(w, overlap_x, device, dtype)
    return wy[:, None] * wx[None, :]


def resize_video_nchw(x: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """x: [F, C, H, W] -> resized spatially."""
    if x.shape[2] == out_h and x.shape[3] == out_w:
        return x
    f, c, _, _ = x.shape
    y = x.reshape(1, f * c, x.shape[2], x.shape[3])
    y = F.interpolate(y, size=(out_h, out_w), mode="bilinear", align_corners=False)
    return y.reshape(f, c, out_h, out_w)


def validation_artifact_to_fchw_float(artifact, device: torch.device) -> torch.Tensor:
    """
    Normalize validation_step output to [F, C, H, W] float in [0, 1].
    Accepts [C, F, H, W] tensor (DOVE S1 decode) or [F, C, H, W], or list of PIL (S2).
    """
    if isinstance(artifact, torch.Tensor):
        t = artifact.detach().float()
        if t.dim() != 4:
            raise ValueError(f"Expected 4D tensor, got {t.shape}")
        # S1: [C, F, H, W] with small C (usually 3)
        if t.shape[0] in (1, 2, 3, 4) and t.shape[2] >= 8 and t.shape[3] >= 8:
            t = t.permute(1, 0, 2, 3).contiguous()
        return t.to(device=device)

    from PIL import Image
    from torchvision import transforms

    to_tensor = transforms.ToTensor()
    if not isinstance(artifact, (list, tuple)):
        raise TypeError(f"Expected PIL list or tensor, got {type(artifact)}")
    frames = []
    for im in artifact:
        if not isinstance(im, Image.Image):
            im = Image.fromarray(im)
        frames.append(to_tensor(im))
    return torch.stack(frames, dim=0).to(device=device)


def stitched_tensor_to_cfhw(pred_fchw: torch.Tensor) -> torch.Tensor:
    """[F, C, H, W] -> [C, F, H, W] for compatibility with existing validate() tensor branch."""
    return pred_fchw.permute(1, 0, 2, 3).contiguous()


def temporal_window_starts(
    F: int, window: int, overlap: int
) -> Tuple[List[int], int, int]:
    """
    Compute start indices for temporal windows along the frame axis using a
    count-first uniform strategy: first pick the minimum window count ``n`` that
    satisfies the requested minimum overlap, then distribute the starts evenly
    so that every adjacent pair of windows has (near) equal overlap.

    This avoids the "last window overlaps too much" problem of a naive sliding
    approach when ``(F - win)`` is not divisible by ``(win - overlap)``.

    Args:
        F: total number of frames.
        window: desired window size. Recommended to be 4N+1 (e.g. 25) to align
            with the 4x temporal VAE compression.
        overlap: the *minimum* overlap (in frames) between adjacent windows,
            used only to decide the window count. The actual overlap used for
            feathering is returned as ``ov_used``.

    Returns:
        (starts, win_eff, ov_used):
            - starts: list of window start indices ``t0`` (inclusive). The last
              start always equals ``F - win_eff`` so windows end exactly at F.
            - win_eff: effective window size actually used.
            - ov_used: actual (approximate) overlap between adjacent windows,
              computed from the uniform stride.
    """
    if F <= 0:
        return [0], max(0, F), 0
    win_eff = max(1, min(int(window), F))
    if F <= win_eff:
        return [0], win_eff, 0

    ov_hint = max(0, min(int(overlap), win_eff - 1))
    stride_min = max(1, win_eff - ov_hint)

    # Minimum window count that covers F with at least ov_hint overlap.
    # (n-1)*stride_min + win_eff >= F  =>  n >= (F - win_eff) / stride_min + 1
    n = max(2, int(math.ceil(float(F - win_eff) / float(stride_min))) + 1)

    # Uniform stride; the last start is anchored at F - win_eff for exact coverage.
    stride = int(round(float(F - win_eff) / float(n - 1)))
    stride = max(1, stride)

    starts = [i * stride for i in range(n - 1)]
    starts.append(F - win_eff)

    # Deduplicate (can happen if F is very short) while preserving order.
    uniq: List[int] = []
    for s in starts:
        if not uniq or s != uniq[-1]:
            uniq.append(s)

    ov_used = max(0, win_eff - stride)
    return uniq, win_eff, ov_used
