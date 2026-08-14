"""
ReefScan India - Change Detection Module
Compares two habitat maps (Year 1 vs Year 2) pixel-by-pixel and classifies
each pixel's transition into: Stable, Bleaching, Coral Loss, Recovery,
New Growth, or Other Change -- per sconfig.CHANGE_RULES.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import rasterio

from reefscan.segformer import config_seg as sconfig

logger = logging.getLogger(__name__)

# Build a lookup array: change_id_lookup[from_class][to_class] -> change_label_id
_CHANGE_LABELS = list(dict.fromkeys(list(sconfig.CHANGE_RULES.values()) + [sconfig.DEFAULT_CHANGE_LABEL]))
CHANGE_LABEL_TO_ID = {label: i for i, label in enumerate(_CHANGE_LABELS)}
CHANGE_ID_TO_LABEL = {i: label for label, i in CHANGE_LABEL_TO_ID.items()}

NODATA_CHANGE_ID = 255


def _build_change_lookup() -> np.ndarray:
    """(num_seg_classes, num_seg_classes) array of change_label_id."""
    n = sconfig.NUM_SEG_CLASSES
    lookup = np.full((n, n), CHANGE_LABEL_TO_ID[sconfig.DEFAULT_CHANGE_LABEL], dtype=np.uint8)
    name_to_id = {v: k for k, v in sconfig.SEG_CLASSES.items()}
    for (from_name, to_name), label in sconfig.CHANGE_RULES.items():
        f, t = name_to_id[from_name], name_to_id[to_name]
        lookup[f, t] = CHANGE_LABEL_TO_ID[label]
    return lookup


CHANGE_LOOKUP = _build_change_lookup()


def detect_change(
    habitat_map_1: np.ndarray,
    habitat_map_2: np.ndarray,
) -> np.ndarray:
    """
    Pixel-wise comparison of two habitat maps.

    Parameters
    ----------
    habitat_map_1, habitat_map_2 : np.ndarray, shape (H, W), uint8
        Class ID maps (0-4). 255 = nodata/unlabeled.

    Returns
    -------
    np.ndarray, shape (H, W), uint8
        Change-label IDs -- see CHANGE_ID_TO_LABEL for the mapping, and
        NODATA_CHANGE_ID (255) where either input pixel was nodata.
    """
    if habitat_map_1.shape != habitat_map_2.shape:
        logger.warning(
            "Resampling habitat map 1 %s to match map 2 shape %s ...",
            habitat_map_1.shape, habitat_map_2.shape
        )
        from scipy.ndimage import zoom
        zoom_factors = (
            habitat_map_2.shape[0] / habitat_map_1.shape[0],
            habitat_map_2.shape[1] / habitat_map_1.shape[1],
        )
        habitat_map_1 = zoom(habitat_map_1, zoom_factors, order=0)


    valid = (habitat_map_1 != 255) & (habitat_map_2 != 255)
    change_map = np.full(habitat_map_1.shape, NODATA_CHANGE_ID, dtype=np.uint8)

    f = habitat_map_1[valid].astype(np.int64)
    t = habitat_map_2[valid].astype(np.int64)
    change_map[valid] = CHANGE_LOOKUP[f, t]

    return change_map


def compute_change_statistics(change_map: np.ndarray) -> Dict[str, float]:
    """
    Percentage of valid (non-nodata) area in each change category, plus
    a headline summary matching the project spec's Output 3 format.
    """
    valid = change_map != NODATA_CHANGE_ID
    total = int(valid.sum())
    if total == 0:
        return {"error": "No valid overlapping pixels between the two habitat maps."}

    stats = {}
    for label_id, label in CHANGE_ID_TO_LABEL.items():
        count = int((change_map == label_id).sum())
        stats[label] = round(100.0 * count / total, 2)

    stats["total_valid_pixels"] = total
    return stats


def save_change_outputs(
    change_map: np.ndarray,
    reference_stack_path: Path,
    year1: int,
    year2: int,
    site_name: str,
) -> Tuple[Path, Path]:
    """Save the change map as GeoTIFF and its statistics as CSV."""
    with rasterio.open(reference_stack_path) as ref:
        profile = ref.profile.copy()
    profile.update(count=1, dtype="uint8", nodata=NODATA_CHANGE_ID, compress="lzw")

    out_dir = sconfig.SEG_CHANGE_MAPS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    tif_path = out_dir / f"{site_name}_change_{year1}_{year2}.tif"
    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(change_map, 1)
    logger.info("Saved change map to %s", tif_path)

    stats = compute_change_statistics(change_map)
    csv_path = out_dir / f"{site_name}_change_stats_{year1}_{year2}.csv"
    with open(csv_path, "w") as f:
        f.write("category,percent_area\n")
        for k, v in stats.items():
            f.write(f"{k},{v}\n")
    logger.info("Saved change statistics to %s", csv_path)

    return tif_path, csv_path


def main():
    parser = argparse.ArgumentParser(description="Run change detection between two habitat maps.")
    parser.add_argument("--map1", required=True, help="Path to habitat map GeoTIFF (earlier year)")
    parser.add_argument("--map2", required=True, help="Path to habitat map GeoTIFF (later year)")
    parser.add_argument("--site", required=True)
    parser.add_argument("--year1", type=int, required=True)
    parser.add_argument("--year2", type=int, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    with rasterio.open(args.map1) as s1:
        m1 = s1.read(1)
    with rasterio.open(args.map2) as s2:
        m2 = s2.read(1)

    change_map = detect_change(m1, m2)
    tif_path, csv_path = save_change_outputs(change_map, Path(args.map1), args.year1, args.year2, args.site)

    stats = compute_change_statistics(change_map)
    print("\n=== Change Detection Summary ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
