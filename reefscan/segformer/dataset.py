"""
ReefScan India - SegFormer Dataset Module
Builds the 10-channel input tensor (6 bands + 4 indices) and extracts
aligned (image_patch, mask_patch) pairs for training/inference.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from reefscan import config
from reefscan.indices import compute_all_indices
from reefscan.segformer import config_seg as sconfig

logger = logging.getLogger(__name__)


def build_input_tensor(stack_path: Path) -> np.ndarray:
    """
    Load a preprocessed band-stack GeoTIFF and build the full multi-channel
    input array (bands + spectral indices), in the channel order defined by
    sconfig.INPUT_CHANNELS.

    Returns
    -------
    np.ndarray, shape (C, H, W), float32
    """
    with rasterio.open(stack_path) as src:
        bands = {}
        for name in ["B02", "B03", "B04", "B08", "B11", "B12"]:
            idx = config.BAND_INDEX[name] + 1
            arr = src.read(idx).astype(np.float32)
            nd = src.nodata
            if nd is not None:
                arr = np.where(arr == nd, np.nan, arr)
            bands[name] = arr

    indices = compute_all_indices(stack_path)

    channels = []
    for name in sconfig.INPUT_CHANNELS:
        if name in bands:
            channels.append(bands[name])
        elif name in indices:
            channels.append(indices[name])
        else:
            raise KeyError(f"Input channel '{name}' not found in bands or indices.")

    tensor = np.stack(channels, axis=0)  # (C, H, W)
    return tensor


def normalize_channels(tensor: np.ndarray) -> np.ndarray:
    """
    Per-channel robust normalization to roughly [0, 1], NaNs -> 0.
    Uses 2nd/98th percentile clipping (more stable than min/max for
    satellite reflectance with outliers/nodata).
    """
    out = np.zeros_like(tensor, dtype=np.float32)
    for c in range(tensor.shape[0]):
        band = tensor[c]
        valid = band[~np.isnan(band)]
        if valid.size == 0:
            continue
        lo, hi = np.percentile(valid, [2, 98])
        if hi - lo < 1e-6:
            hi = lo + 1e-6
        norm = (band - lo) / (hi - lo)
        norm = np.clip(np.nan_to_num(norm, nan=0.0), 0.0, 1.0)
        out[c] = norm
    return out


def extract_patch_coords(
    height: int, width: int,
    patch_size: int = sconfig.PATCH_SIZE,
    stride: int = sconfig.PATCH_STRIDE,
) -> List[Tuple[int, int]]:
    """Return (row, col) top-left coordinates for a sliding-window patch grid."""
    coords = []
    rows = list(range(0, max(height - patch_size, 0) + 1, stride))
    cols = list(range(0, max(width - patch_size, 0) + 1, stride))
    if not rows:
        rows = [0]
    if not cols:
        cols = [0]
    for r in rows:
        for c in cols:
            coords.append((r, c))
    return coords


def _pad_to_patch(arr: np.ndarray, patch_size: int, pad_value: float) -> np.ndarray:
    """Pad a (C,H,W) or (H,W) array so H,W >= patch_size."""
    is_2d = arr.ndim == 2
    if is_2d:
        arr = arr[np.newaxis, ...]
    c, h, w = arr.shape
    pad_h = max(patch_size - h, 0)
    pad_w = max(patch_size - w, 0)
    if pad_h or pad_w:
        arr = np.pad(
            arr, ((0, 0), (0, pad_h), (0, pad_w)),
            mode="constant", constant_values=pad_value,
        )
    return arr[0] if is_2d else arr


class HabitatPatchDataset(Dataset):
    """
    Loads all labeled pixels from a set of (band-stack, mask) pairs, cut
    into fixed-size patches. Patches with no valid (non-255) labels at all
    are skipped so training only sees informative regions.
    """

    def __init__(
        self,
        stack_mask_pairs: List[Tuple[Path, Path]],
        patch_size: int = sconfig.PATCH_SIZE,
        stride: int = sconfig.PATCH_STRIDE,
        min_labeled_fraction: float = 0.01,
        augment: bool = False,
    ):
        self.patch_size = patch_size
        self.augment = augment
        self.samples = []  # list of (stack_path, mask_path, row, col)
        self._tensor_cache = {}
        self._mask_cache = {}

        for stack_path, mask_path in stack_mask_pairs:
            with rasterio.open(stack_path) as ref:
                h, w = ref.height, ref.width

            mask = self._load_mask(mask_path)
            self._mask_cache[mask_path] = mask
            if mask.shape != (h, w):
                logger.warning(
                    "Mask shape %s != stack shape %s for %s -- skipping.",
                    mask.shape, (h, w), stack_path.name,
                )
                continue

            for r, c in extract_patch_coords(h, w, patch_size, stride):
                r2, c2 = min(r + patch_size, h), min(c + patch_size, w)
                sub = mask[r:r2, c:c2]
                labeled_frac = float((sub != 255).mean())
                if labeled_frac >= min_labeled_fraction:
                    self.samples.append((stack_path, mask_path, r, c))

        logger.info("Dataset built: %d patches from %d scenes (augment=%s).",
                    len(self.samples), len(stack_mask_pairs), self.augment)

    @staticmethod
    def _load_mask(mask_path: Path) -> np.ndarray:
        if mask_path.suffix == ".npy":
            return np.load(mask_path)
        with rasterio.open(mask_path) as src:
            return src.read(1)

    def _get_tensor(self, stack_path: Path) -> np.ndarray:
        if stack_path not in self._tensor_cache:
            tensor = build_input_tensor(stack_path)
            tensor = normalize_channels(tensor)
            self._tensor_cache[stack_path] = tensor
        return self._tensor_cache[stack_path]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        stack_path, mask_path, r, c = self.samples[idx]
        ps = self.patch_size

        tensor = self._get_tensor(stack_path)
        mask = self._mask_cache.get(mask_path, self._load_mask(mask_path))

        img_patch = tensor[:, r:r + ps, c:c + ps]
        mask_patch = mask[r:r + ps, c:c + ps]


        img_patch = _pad_to_patch(img_patch, ps, pad_value=0.0)
        mask_patch = _pad_to_patch(mask_patch, ps, pad_value=255)

        if self.augment:
            # Spatial augmentations (flips & rotations)
            if np.random.rand() > 0.5:
                img_patch = np.flip(img_patch, axis=2).copy()
                mask_patch = np.flip(mask_patch, axis=1).copy()
            if np.random.rand() > 0.5:
                img_patch = np.flip(img_patch, axis=1).copy()
                mask_patch = np.flip(mask_patch, axis=0).copy()
            rot_k = np.random.choice([0, 1, 2, 3])
            if rot_k > 0:
                img_patch = np.rot90(img_patch, k=rot_k, axes=(1, 2)).copy()
                mask_patch = np.rot90(mask_patch, k=rot_k, axes=(0, 1)).copy()

            # Intensity jitter (brightness & noise)
            if np.random.rand() > 0.5:
                scale = np.random.uniform(0.9, 1.1)
                img_patch = np.clip(img_patch * scale, 0.0, 1.0)
            if np.random.rand() > 0.5:
                noise = np.random.normal(0, 0.01, size=img_patch.shape).astype(np.float32)
                img_patch = np.clip(img_patch + noise, 0.0, 1.0)

        return (
            torch.from_numpy(img_patch).float(),
            torch.from_numpy(mask_patch).long(),
        )

