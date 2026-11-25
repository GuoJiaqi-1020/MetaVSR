"""Sender-side Canny extraction and main-method MAE patch selection."""

from dataclasses import dataclass
import random
from typing import Tuple
import cv2
import numpy as np


@dataclass
class CannyParams:
    """Parameters that control Canny edge extraction on the HQ image."""

    threshold1: float = 50.0
    threshold2: float = 150.0
    kernel_size: int = 5
    sigma: float = 1.4


def _ensure_rgb_uint8(image: np.ndarray, *, name: str) -> np.ndarray:
    """Normalize RGB image input to uint8 (H, W, 3).

    Supports float inputs in either [0, 1] or [0, 255].
    """
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3), got {arr.shape}")

    if arr.dtype == np.uint8:
        return arr

    if np.issubdtype(arr.dtype, np.floating):
        max_val = float(np.nanmax(arr)) if arr.size > 0 else 0.0
        if max_val <= 1.0:
            arr = arr * 255.0
        return np.clip(arr, 0.0, 255.0).round().astype(np.uint8)

    if np.issubdtype(arr.dtype, np.integer):
        return np.clip(arr, 0, 255).astype(np.uint8)

    raise TypeError(f"{name} has unsupported dtype: {arr.dtype}")


def _compute_canny(image_rgb: np.ndarray, params: CannyParams) -> np.ndarray:
    """Apply Canny edge detection on an RGB image.

    Returns a single-channel uint8 edge map of shape (H, W).
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    if params.kernel_size > 1:
        gray = cv2.GaussianBlur(
            gray,
            (params.kernel_size, params.kernel_size),
            params.sigma,
        )
    edges = cv2.Canny(
        gray,
        params.threshold1,
        params.threshold2,
        apertureSize=3,
        L2gradient=True,
    )
    return edges


def _patchify_mae(
    mae_map: np.ndarray,
    patch_size: int,
) -> Tuple[np.ndarray, int, int]:
    """Reshape a (H, W) MAE map into non-overlapping patches and average.

    Returns:
        patch_mae: (gh, gw) float64 array
        Hc: cropped height (multiple of patch_size)
        Wc: cropped width  (multiple of patch_size)
    """
    H, W = mae_map.shape[:2]
    Hc = (H // patch_size) * patch_size
    Wc = (W // patch_size) * patch_size
    cropped = mae_map[:Hc, :Wc].astype(np.float64)
    gh, gw = Hc // patch_size, Wc // patch_size
    patch_mae = cropped.reshape(gh, patch_size, gw, patch_size).mean(axis=(1, 3))
    return patch_mae, Hc, Wc


def patch_mask_top_fraction(
    weight: np.ndarray,
    top_fraction: float,
) -> np.ndarray:
    """Boolean patch mask: **True** on the ``top_fraction`` fraction of cells with
    largest *weight* (e.g. ``err_lq_patch``). Ties at the cutoff are broken
    arbitrarily so the selected count is ``ceil(top_fraction * gh * gw)`` (at least 1).

    This is an alternative to greedy rectangle selection: selected patches may
    be non-contiguous.
    """
    if not 0.0 < top_fraction <= 1.0:
        raise ValueError(f"top_fraction must be in (0, 1], got {top_fraction}")
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"weight must be 2D (gh, gw), got {w.shape}")
    gh, gw = w.shape
    flat = w.ravel()
    n = int(flat.size)
    k = max(1, int(np.ceil(top_fraction * n)))
    idx = np.argpartition(-flat, k - 1)[:k]
    mask_flat = np.zeros(n, dtype=bool)
    mask_flat[idx] = True
    return mask_flat.reshape(gh, gw)


EDGE_MASK_TOP_FRACTION_PERCENT_TIERS = (
    1,
    1,
    2,
    2,
    3,
    3,
    4,
    4,
    5,
    5,
    6,
    7,
    8,
    9,
    10,
    15,
    20,
    50,
)


def select_edges(
    hq_rgb,
    lq_rgb,
    *,
    patch_size=20,
    top_fraction=0.1,
    canny_params=None,
    patch_align_mode="crop",
):
    """Keep Canny edges in the highest-MAE patches of bicubic LQ versus HQ.

    ``pad`` retains the full image extent for offline preparation; ``crop``
    follows the training snapshot on patch-aligned crops. Selection is independent
    for every frame. Returned values are uint8 binary pixels (0 or 255).
    """
    if patch_size < 1:
        raise ValueError("patch_size must be positive")
    hq = _ensure_rgb_uint8(hq_rgb, name="hq_rgb")
    lq = _ensure_rgb_uint8(lq_rgb, name="lq_rgb")
    height, width = hq.shape[:2]
    lq = cv2.resize(lq, (width, height), interpolation=cv2.INTER_CUBIC)
    if patch_align_mode == "pad":
        pad_h, pad_w = (-height) % patch_size, (-width) % patch_size
        hq = np.pad(hq, ((0, pad_h), (0, pad_w), (0, 0)))
        lq = np.pad(lq, ((0, pad_h), (0, pad_w), (0, 0)))
    elif patch_align_mode != "crop":
        raise ValueError("patch_align_mode must be crop or pad")
    if min(hq.shape[:2]) < patch_size:
        raise ValueError("Image is smaller than a patch; use pad alignment")
    error = np.abs(hq.astype(np.float32) - lq.astype(np.float32)).mean(axis=-1)
    weights, cropped_h, cropped_w = _patchify_mae(error, patch_size)
    mask = patch_mask_top_fraction(weights, top_fraction)
    pixels = np.repeat(np.repeat(mask, patch_size, axis=0), patch_size, axis=1)
    edges = _compute_canny(hq, canny_params or CannyParams())[:cropped_h, :cropped_w]
    result = np.where(pixels, edges, 0).astype(np.uint8)
    return result[:height, :width]


def get_edge_with_augmentation(
    hq_frames, lq_frames, *, patch_size=20, canny_params=None, probability=0.8
):
    """Sample a shared retention fraction, then select each frame's patches."""
    if not hq_frames or len(hq_frames) != len(lq_frames):
        raise ValueError("HQ and LQ must contain the same nonzero number of frames")
    if not 0 <= probability <= 1:
        raise ValueError("probability must be between zero and one")
    fraction = (
        random.choice(EDGE_MASK_TOP_FRACTION_PERCENT_TIERS) / 100
        if random.uniform(0, 1) < probability
        else 1.0
    )
    return [
        select_edges(
            hq,
            lq,
            patch_size=patch_size,
            top_fraction=fraction,
            canny_params=canny_params,
        )
        for hq, lq in zip(hq_frames, lq_frames)
    ]
