"""
ReefScan India - SegFormer Label Handling
===========================================================================
IMPORTANT CONTEXT (read this before running anything in this module):

The existing data/labels/*.geojson files are 36 sparse POINT samples per
site with a `health_label` field (healthy / stressed / bleaching /
recovering / degraded). That is enough to train the pixel-vector Random
Forest model, but it is NOT enough to train SegFormer, which needs a dense
pixel mask (every pixel in the image assigned a class) for full images.

There is no shortcut around this: semantic segmentation needs real ground
truth. This module gives you two paths:

1. rasterize_polygon_labels()  -- THE REAL PATH.
   Once you (or a teammate) manually draw polygons over a true-color
   composite in QGIS for each of the 5 classes, this converts those
   polygons into a pixel mask aligned to your Sentinel-2 stack. See
   README_SEGFORMER.md for the QGIS labeling workflow.

2. generate_weak_labels()      -- SMOKE-TEST PATH ONLY.
   Produces an approximate mask using simple spectral-index thresholds
   (NDWI for water, NDVI/NDCI for algae, brightness for sand/coral,
   coral vs bleached split via relative reflectance). This lets you run
   the full training/inference/change-detection pipeline end-to-end
   RIGHT NOW to confirm everything works and to generate placeholder
   figures. It is NOT scientifically valid ground truth and results from
   it should not go in the paper as-is -- use it only to validate the
   code path while real labels are being drawn.
===========================================================================
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize

from reefscan import config
from reefscan.segformer import config_seg as sconfig

logger = logging.getLogger(__name__)


def rasterize_polygon_labels(
    geojson_path: Path,
    reference_stack_path: Path,
    class_field: str = "class_name",
    class_map: Optional[Dict[str, int]] = None,
    out_path: Optional[Path] = None,
) -> np.ndarray:
    """
    Convert manually-drawn polygon labels into a pixel mask aligned to a
    reference band stack.

    Parameters
    ----------
    geojson_path : Path
        Path to a GeoJSON/Shapefile of polygons, each with a property
        (default 'class_name') holding one of sconfig.SEG_CLASS_NAMES.
    reference_stack_path : Path
        A preprocessed band-stack GeoTIFF (defines the output grid/CRS).
    class_field : str
        Property name in the polygon file holding the class string.
    class_map : dict, optional
        Maps class string -> integer ID. Defaults to sconfig.SEG_CLASSES
        inverted (name -> id).
    out_path : Path, optional
        If given, saves the mask as a single-band GeoTIFF (255 = unlabeled).

    Returns
    -------
    np.ndarray, shape (H, W), dtype uint8
        Pixel mask: class IDs 0-4, 255 = unlabeled/background.
    """
    class_map = class_map or {v: k for k, v in sconfig.SEG_CLASSES.items()}

    with rasterio.open(reference_stack_path) as ref:
        out_shape = (ref.height, ref.width)
        transform = ref.transform
        crs = ref.crs

    gdf = gpd.read_file(geojson_path)
    if gdf.crs != crs:
        gdf = gdf.to_crs(crs)

    if class_field not in gdf.columns:
        raise ValueError(
            f"'{class_field}' column not found in {geojson_path.name}. "
            f"Available columns: {list(gdf.columns)}. "
            f"Make sure your QGIS labels include a '{class_field}' attribute "
            f"with values from: {sconfig.SEG_CLASS_NAMES}"
        )

    unknown = set(gdf[class_field].unique()) - set(class_map.keys())
    if unknown:
        logger.warning(
            "Polygon labels contain class names not in the 5-class scheme "
            "and will be skipped: %s", unknown,
        )

    shapes = [
        (geom, class_map[cls])
        for geom, cls in zip(gdf.geometry, gdf[class_field])
        if cls in class_map
    ]

    if not shapes:
        raise ValueError(
            f"No valid labeled polygons found in {geojson_path.name} after "
            f"matching against class scheme {sconfig.SEG_CLASS_NAMES}."
        )

    mask = rasterize(
        shapes,
        out_shape=out_shape,
        transform=transform,
        fill=255,          # unlabeled background
        dtype="uint8",
    )

    logger.info(
        "Rasterized %d polygons from %s -> mask %s, %d labeled pixels",
        len(shapes), geojson_path.name, mask.shape, int((mask != 255).sum()),
    )

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        profile = {
            "driver": "GTiff", "height": mask.shape[0], "width": mask.shape[1],
            "count": 1, "dtype": "uint8", "crs": crs, "transform": transform,
            "nodata": 255, "compress": "lzw",
        }
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(mask, 1)
        logger.info("Saved mask to %s", out_path)

    return mask


def generate_weak_labels(
    band_arrays: Dict[str, np.ndarray],
    index_arrays: Dict[str, np.ndarray],
    out_path: Optional[Path] = None,
) -> np.ndarray:
    """
    SMOKE-TEST ONLY -- see module docstring. Produces an approximate 5-class
    mask from simple spectral-index thresholds, with no ground truth
    verification. Use only to validate that the training/inference/change-
    detection code runs correctly; do not use these masks for reported
    results.

    Rules (heuristic, tune thresholds per site if needed):
      water          : NDWI > 0.2
      sand           : NDWI <= 0.2 and mean visible brightness > 0.20 (bright, low veg)
      algae          : FAI > 0.01 or NDCI > 0.05 or NDVI > 0.05 (chlorophyll/algal signal)
      bleached_coral : remaining shallow pixels with high brightness (>0.15)
      healthy_coral  : remaining shallow pixels (darker, live coral)
    """
    ndwi = index_arrays["NDWI"]
    ndci = index_arrays.get("NDCI", np.zeros_like(ndwi))
    ndvi = index_arrays.get("NDVI", np.zeros_like(ndwi))
    fai_arr = index_arrays.get("FAI", np.zeros_like(ndwi))

    brightness = np.nanmean(
        np.stack([band_arrays["B02"], band_arrays["B03"], band_arrays["B04"]]),
        axis=0,
    )

    mask = np.full(ndwi.shape, 255, dtype=np.uint8)  # 255 = unlabeled/nodata
    valid = ~np.isnan(ndwi)

    water = valid & (ndwi > 0.2)
    mask[water] = 4  # water

    shallow = valid & ~water
    algae = shallow & ((fai_arr > 0.01) | (ndci > 0.05) | (ndvi > 0.05))
    mask[algae] = 2  # algae

    remaining = shallow & ~algae
    sand = remaining & (brightness > 0.20)
    mask[sand] = 3  # sand

    reef = remaining & ~sand
    bleached = reef & (brightness > 0.15)
    mask[bleached] = 1  # bleached_coral

    healthy = reef & ~bleached
    mask[healthy] = 0  # healthy_coral

    n_labeled = int((mask != 255).sum())
    logger.warning(
        "Generated WEAK/heuristic labels (%d pixels) -- for pipeline "
        "smoke-testing only, NOT for reported results.", n_labeled,
    )

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, mask)
        logger.info("Saved weak-label mask to %s", out_path)

    return mask

