"""
ReefScan India - Preprocessing Module
Handles: AOI cropping, band resampling to 10m, cloud/land masking, and
writing processed multi-band GeoTIFFs ready for index computation.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.mask import mask as rio_mask
from rasterio.transform import from_bounds
from rasterio.warp import calculate_default_transform, reproject
from shapely.geometry import box, mapping

from reefscan import config
from reefscan.download import get_band_paths, parse_scene_date

logger = logging.getLogger(__name__)


# ─── AOI helpers ─────────────────────────────────────────────────────────────

def bbox_to_geojson(bbox: List[float]) -> dict:
    """Convert [min_lon, min_lat, max_lon, max_lat] -> GeoJSON geometry dict."""
    return mapping(box(*bbox))


# ─── Single-band read / resample ─────────────────────────────────────────────

def read_band(
    band_path: Path,
    aoi_geom: Optional[dict] = None,
    target_shape: Optional[Tuple[int, int]] = None,
    nodata: float = 0.0,
) -> Tuple[np.ndarray, dict]:
    """
    Read a single Sentinel-2 JP2 band, optionally clipping to an AOI and
    resampling to a target pixel shape.

    Parameters
    ----------
    band_path : Path
        Path to a .jp2 raster file.
    aoi_geom : dict, optional
        GeoJSON geometry for cropping.
    target_shape : (rows, cols), optional
        If provided, resample output to this shape (for aligning 20m/60m bands
        to the 10m grid).
    nodata : float
        Value to use for nodata pixels.

    Returns
    -------
    data : np.ndarray  shape (H, W)
    meta : dict  rasterio profile of the output raster
    """
    with rasterio.open(band_path) as src:
        if aoi_geom is not None:
            if src.crs and src.crs.to_string() != "EPSG:4326":
                from rasterio.warp import transform_geom
                geom_proj = transform_geom("EPSG:4326", src.crs, aoi_geom)
            else:
                geom_proj = aoi_geom

            data, transform = rio_mask(
                src, [geom_proj], crop=True, nodata=nodata, filled=True
            )

            meta = src.meta.copy()
            meta.update({
                "height": data.shape[1],
                "width": data.shape[2],
                "transform": transform,
                "nodata": nodata,
            })
            data = data[0].astype(np.float32)
        else:
            data = src.read(1).astype(np.float32)
            meta = src.meta.copy()

        # Resample to target shape if needed (align coarser bands to 10m grid)
        if target_shape is not None and data.shape != target_shape:
            from rasterio.enums import Resampling as RS
            import rasterio.transform as rt

            rows, cols = target_shape
            src_rows, src_cols = data.shape

            # Build a new transform scaled to the target shape
            new_transform = rasterio.transform.from_bounds(
                *rasterio.transform.array_bounds(
                    src_rows, src_cols, meta["transform"]
                ),
                cols,
                rows,
            )

            resampled = np.empty((rows, cols), dtype=np.float32)
            reproject(
                source=data,
                destination=resampled,
                src_transform=meta["transform"],
                src_crs=src.crs,
                dst_transform=new_transform,
                dst_crs=src.crs,
                resampling=RS.bilinear,
            )
            data = resampled
            meta.update({"height": rows, "width": cols, "transform": new_transform})

    return data, meta


# ─── Multi-band stack builder ─────────────────────────────────────────────────

def build_band_stack(
    safe_dir: Path,
    site_name: str,
    output_dir: Optional[Path] = None,
    scale_factor: float = 10000.0,
) -> Path:
    """
    Read all 13 Sentinel-2 bands from a .SAFE folder, crop to the site AOI,
    resample coarser bands to 10m, scale to [0,1] reflectance, and write a
    13-band GeoTIFF.

    Parameters
    ----------
    safe_dir : Path
    site_name : str
    output_dir : Path, optional  Defaults to config.PROCESSED_DIR / site_name
    scale_factor : float
        Sentinel-2 L2A stores reflectance as integer * 10000.

    Returns
    -------
    Path to the output GeoTIFF.
    """
    site = config.SITES[site_name]
    aoi_geom = bbox_to_geojson(site["bbox"])
    date_str = parse_scene_date(safe_dir)

    output_dir = output_dir or (config.PROCESSED_DIR / site_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{site_name}_{date_str}_stack.tif"

    if out_path.exists():
        logger.info("Stack already exists: %s — skipping.", out_path.name)
        return out_path

    band_paths = get_band_paths(safe_dir)
    if not band_paths:
        raise FileNotFoundError(f"No band files found in {safe_dir}")

    logger.info("Building band stack for %s | %s ...", site_name, date_str)

    # Read the primary 10m band first to establish the reference shape/transform
    ref_band = "B02"
    ref_data, ref_meta = read_band(band_paths[ref_band], aoi_geom=aoi_geom)
    target_shape = ref_data.shape  # (H, W)

    stacked_bands = []
    band_descriptions = []

    for band_name in config.ALL_BANDS:
        if band_name not in band_paths:
            logger.warning("Band %s missing — filling with zeros.", band_name)
            data = np.zeros(target_shape, dtype=np.float32)
        else:
            data, _ = read_band(
                band_paths[band_name],
                aoi_geom=aoi_geom,
                target_shape=target_shape,
            )

        # Scale reflectance to [0, 1]
        data = np.clip(data / scale_factor, 0.0, 1.0)
        stacked_bands.append(data)
        band_descriptions.append(band_name)

    stack = np.stack(stacked_bands, axis=0)  # (13, H, W)

    # Write output GeoTIFF
    out_meta = ref_meta.copy()
    out_meta.update({
        "driver": "GTiff",
        "dtype": "float32",
        "count": len(stacked_bands),
        "nodata": -9999.0,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    })

    with rasterio.open(out_path, "w", **out_meta) as dst:
        dst.write(stack)
        for i, desc in enumerate(band_descriptions, start=1):
            dst.update_tags(i, name=desc)

    logger.info("Saved band stack: %s  shape=%s", out_path.name, stack.shape)
    return out_path


# ─── Water mask ───────────────────────────────────────────────────────────────

def apply_water_mask(
    stack_path: Path,
    ndwi_threshold: float = config.NDWI_WATER_THRESHOLD,
) -> np.ndarray:
    """
    Compute a boolean water mask from a band stack using NDWI.
    True = water pixel (keep), False = land/cloud (exclude).

    NDWI = (B03 - B08) / (B03 + B08)

    Parameters
    ----------
    stack_path : Path
        Path to a 13-band stacked GeoTIFF.
    ndwi_threshold : float
        Pixels with NDWI > threshold are classified as water.

    Returns
    -------
    np.ndarray  shape (H, W) bool
    """
    with rasterio.open(stack_path) as src:
        b03 = src.read(config.BAND_INDEX["B03"] + 1).astype(np.float32)
        b08 = src.read(config.BAND_INDEX["B08"] + 1).astype(np.float32)

    denom = b03 + b08
    denom = np.where(denom == 0, 1e-9, denom)
    ndwi = (b03 - b08) / denom

    water_mask = ndwi > ndwi_threshold
    logger.info(
        "Water mask applied: %.1f%% pixels classified as water.",
        100.0 * water_mask.sum() / water_mask.size,
    )
    return water_mask


def read_stack_as_array(stack_path: Path) -> Tuple[np.ndarray, dict]:
    """
    Read a stacked GeoTIFF and return (array, profile).
    array shape: (bands, H, W)
    """
    with rasterio.open(stack_path) as src:
        data = src.read().astype(np.float32)
        profile = src.profile
    return data, profile


def save_single_band(
    data: np.ndarray,
    reference_profile: dict,
    output_path: Path,
    band_name: str = "band",
) -> None:
    """Save a single 2D array as a GeoTIFF using a reference profile."""
    profile = reference_profile.copy()
    profile.update({
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "compress": "lzw",
        "nodata": -9999.0,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(data.astype(np.float32), 1)
        dst.update_tags(1, name=band_name)
    logger.debug("Saved raster: %s", output_path.name)


def preprocess_site(
    site_name: str,
    safe_dirs: List[Path],
) -> List[Path]:
    """
    Run the full preprocessing pipeline for all scenes of a given site.

    Returns
    -------
    List of paths to processed 13-band stack GeoTIFFs.
    """
    stacks = []
    for safe_dir in safe_dirs:
        try:
            stack_path = build_band_stack(safe_dir, site_name)
            stacks.append(stack_path)
        except Exception as exc:
            logger.error("Failed to preprocess %s: %s", safe_dir.name, exc)
    logger.info("Preprocessing complete for %s: %d stacks.", site_name, len(stacks))
    return stacks
