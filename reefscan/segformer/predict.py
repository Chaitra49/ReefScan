"""
ReefScan India - SegFormer Prediction Module
Runs sliding-window inference over a full preprocessed scene and stitches
patch predictions into a single habitat map GeoTIFF.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F

from reefscan.segformer import config_seg as sconfig
from reefscan.segformer.dataset import build_input_tensor, normalize_channels
from reefscan.segformer.model import load_checkpoint

logger = logging.getLogger(__name__)


def predict_habitat_map(
    stack_path: Path,
    checkpoint_path: Path,
    device: str = None,
    patch_size: int = sconfig.PATCH_SIZE,
) -> np.ndarray:
    """
    Run SegFormer inference over a full scene using non-overlapping tiling
    (with edge padding), returning a full-resolution habitat map.

    Returns
    -------
    np.ndarray, shape (H, W), uint8
        Class IDs 0-4 per sconfig.SEG_CLASSES. Nodata/land pixels are left
        as whatever class scores highest -- mask separately if needed.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(checkpoint_path, device=device)

    tensor = build_input_tensor(stack_path)          # (C, H, W)
    tensor = normalize_channels(tensor)
    c, h, w = tensor.shape

    pad_h = (patch_size - h % patch_size) % patch_size
    pad_w = (patch_size - w % patch_size) % patch_size
    padded = np.pad(tensor, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant")

    ph, pw = padded.shape[1], padded.shape[2]
    habitat_map = np.zeros((ph, pw), dtype=np.uint8)

    logger.info("Running inference over %d x %d scene in %dx%d tiles ...", h, w, patch_size, patch_size)

    with torch.no_grad():
        for r in range(0, ph, patch_size):
            for col in range(0, pw, patch_size):
                patch = padded[:, r:r + patch_size, col:col + patch_size]
                x = torch.from_numpy(patch).float().unsqueeze(0).to(device)  # (1,C,ps,ps)

                logits = model(pixel_values=x).logits
                logits_up = F.interpolate(logits, size=(patch_size, patch_size),
                                           mode="bilinear", align_corners=False)
                pred = logits_up.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

                habitat_map[r:r + patch_size, col:col + patch_size] = pred

    habitat_map = habitat_map[:h, :w]  # crop back to original size

    with rasterio.open(stack_path) as ref:
        profile = ref.profile.copy()
    profile.update(count=1, dtype="uint8", nodata=255, compress="lzw")

    out_name = stack_path.stem.replace("_stack", "") + "_habitat_map.tif"
    out_path = sconfig.SEG_HABITAT_MAPS_DIR / out_name
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(habitat_map, 1)
    logger.info("Saved habitat map to %s", out_path)

    return habitat_map


def main():
    parser = argparse.ArgumentParser(description="Predict a habitat map for one scene.")
    parser.add_argument("--stack", required=True, help="Path to a preprocessed band-stack GeoTIFF")
    parser.add_argument("--checkpoint", required=True, help="Path to a trained SegFormer .pt checkpoint")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    predict_habitat_map(Path(args.stack), Path(args.checkpoint))


if __name__ == "__main__":
    main()
