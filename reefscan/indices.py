"""
ReefScan India - Spectral Indices Module
Computes all six spectral indices described in Section 4 of the master guide:
  NDWI, NDCI, TI (Turbidity Index), SWIR Ratio, NDVI, DII

All functions accept numpy arrays of shape (H, W) or read directly from a
13-band stacked GeoTIFF path.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import rasterio

from reefscan import config
from reefscan.preprocess import save_single_band

logger = logging.getLogger(__name__)

# Small epsilon to avoid division by zero
_EPS = 1e-9


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide, replacing near-zero denominators with NaN."""
    denom = np.where(np.abs(denominator) < _EPS, np.nan, denominator)
    return np.divide(numerator, denom, where=~np.isnan(denom),
                     out=np.full_like(numerator, np.nan))


# ─── Individual index functions ───────────────────────────────────────────────

def ndwi(b03: np.ndarray, b08: np.ndarray) -> np.ndarray:
    """
    Normalized Difference Water Index
    NDWI = (B03 - B08) / (B03 + B08)

    Interpretation:
      > 0.3  : Open water (clear, deep)
      0.0-0.3: Shallow water / possible sediment
      < 0.0  : Land, vegetation, or very turbid water

    Used to mask land and focus analysis on the shallow reef zone.
    """
    return _safe_divide(b03 - b08, b03 + b08)


def ndci(b05: np.ndarray, b04: np.ndarray) -> np.ndarray:
    """
    Normalized Difference Chlorophyll Index
    NDCI = (B05 - B04) / (B05 + B04)

    Interpretation:
      > 0.2  : High chlorophyll — algal bloom or overgrowth on dead coral
      < 0.0  : Clear water, healthy coral

    A spike in NDCI 3-6 months post-bleaching indicates coral mortality.
    """
    return _safe_divide(b05 - b04, b05 + b04)


def turbidity_index(b03: np.ndarray, b08: np.ndarray) -> np.ndarray:
    """
    Turbidity Index (TI) — simple ratio variant
    TI = B03 / B08

    High TI: murky water with suspended sediment
    Low TI : clear water

    Also available: NDTI = (B04 - B03) / (B04 + B03)
    """
    return _safe_divide(b03, b08)


def ndti(b04: np.ndarray, b03: np.ndarray) -> np.ndarray:
    """
    Normalized Difference Turbidity Index
    NDTI = (B04 - B03) / (B04 + B03)
    """
    return _safe_divide(b04 - b03, b04 + b03)


def swir_ratio(b11: np.ndarray, b12: np.ndarray) -> np.ndarray:
    """
    Short-Wave Infrared Ratio
    SWIR = B11 / B12

    Distinguishes carbonate-dominated substrates (reef-derived) from
    silicate-dominated substrates (land-derived sediment).
    Useful for detecting sediment plumes stressing reefs.
    """
    return _safe_divide(b11, b12)


def ndvi(b08: np.ndarray, b04: np.ndarray) -> np.ndarray:
    """
    Normalized Difference Vegetation Index
    NDVI = (B08 - B04) / (B08 + B04)

    > 0.3  : Dense vegetation — seagrass beds, mangroves
    <= 0.0 : Water, sand, or bare substrate

    Maps seagrass extent around reefs. Some algae on dead coral also show
    elevated NDVI.
    """
    return _safe_divide(b08 - b04, b08 + b04)


def fai(b08: np.ndarray, b04: np.ndarray, b11: np.ndarray) -> np.ndarray:
    """
    Floating Algae Index (FAI) — Hu (2009)
    FAI = B08 - [B04 + (B11 - B04) * (lambda_B08 - lambda_B04) / (lambda_B11 - lambda_B04)]

    For Sentinel-2:
      lambda_B04 = 665 nm, lambda_B08 = 842 nm, lambda_B11 = 1610 nm
      Factor = (842 - 665) / (1610 - 665) = 177 / 945 approx 0.1873
    """
    baseline = b04 + (b11 - b04) * (177.0 / 945.0)
    return b08 - baseline


def depth_invariant_index(
    bi: np.ndarray,
    bj: np.ndarray,
    ki_kj_ratio: Optional[float] = None,
) -> np.ndarray:
    """
    Depth-Invariant Index (DII) — Lyzenga (1978)
    DII = ln(Bi) - (Ki/Kj) * ln(Bj)

    Removes the effect of water depth from spectral signals so reefs at
    different depths can be compared fairly.

    Parameters
    ----------
    bi, bj : np.ndarray
        Reflectance arrays for bands i and j.
    ki_kj_ratio : float, optional
        Ratio of attenuation coefficients Ki/Kj. If None, it is estimated
        from the image using the variance/covariance method (Lyzenga 1978):
            Ki/Kj = sqrt(Var(ln Bi) / Var(ln Bj))

    Returns
    -------
    np.ndarray  DII values
    """
    # Clip to positive values before log
    bi_safe = np.where(bi > _EPS, bi, _EPS)
    bj_safe = np.where(bj > _EPS, bj, _EPS)

    ln_bi = np.log(bi_safe)
    ln_bj = np.log(bj_safe)

    if ki_kj_ratio is None:
        # Estimate ratio from image statistics (Lyzenga method)
        var_bi = np.nanvar(ln_bi)
        var_bj = np.nanvar(ln_bj)
        ki_kj_ratio = np.sqrt(var_bi / var_bj) if var_bj > _EPS else 1.0
        logger.debug("Estimated Ki/Kj ratio: %.4f", ki_kj_ratio)

    dii = ln_bi - ki_kj_ratio * ln_bj
    return dii


# ─── Batch index computation from a stacked GeoTIFF ──────────────────────────

def compute_all_indices(
    stack_path: Path,
    water_mask: Optional[np.ndarray] = None,
    save_dir: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    """
    Load a 13-band stacked GeoTIFF and compute all spectral indices.

    Parameters
    ----------
    stack_path : Path
        Path to a preprocessed 13-band GeoTIFF (output of preprocess.build_band_stack).
    water_mask : np.ndarray, optional
        Boolean array (H, W); if provided, land pixels are set to NaN.
    save_dir : Path, optional
        If provided, each index is saved as an individual GeoTIFF here.

    Returns
    -------
    dict mapping index name -> np.ndarray (H, W)
    """
    logger.info("Computing spectral indices for %s ...", stack_path.name)

    with rasterio.open(stack_path) as src:
        profile = src.profile

        def band(name: str) -> np.ndarray:
            idx = config.BAND_INDEX[name] + 1  # rasterio is 1-indexed
            arr = src.read(idx).astype(np.float32)
            # Replace nodata with NaN
            nd = src.nodata
            if nd is not None:
                arr = np.where(arr == nd, np.nan, arr)
            return arr

        B03 = band("B03")
        B04 = band("B04")
        B05 = band("B05")
        B08 = band("B08")
        B11 = band("B11")
        B12 = band("B12")
        B02 = band("B02")  # for DII (blue-green pair)

    indices: Dict[str, np.ndarray] = {
        "NDWI":       ndwi(B03, B08),
        "NDCI":       ndci(B05, B04),
        "TI":         turbidity_index(B03, B08),
        "NDTI":       ndti(B04, B03),
        "SWIR_Ratio": swir_ratio(B11, B12),
        "NDVI":       ndvi(B08, B04),
        "DII":        depth_invariant_index(B02, B03),  # Blue vs Green pair
        "FAI":        fai(B08, B04, B11),
    }

    # Apply water mask — set land pixels to NaN
    if water_mask is not None:
        for name, arr in indices.items():
            indices[name] = np.where(water_mask, arr, np.nan)

    # Optionally save each index as a GeoTIFF
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        # Build a single-band profile from the stack profile
        single_profile = profile.copy()
        single_profile.update({"count": 1, "dtype": "float32", "nodata": -9999.0,
                                "compress": "lzw"})

        stem = stack_path.stem.replace("_stack", "")
        for name, arr in indices.items():
            out_path = save_dir / f"{stem}_{name}.tif"
            arr_out = np.where(np.isnan(arr), -9999.0, arr).astype(np.float32)
            with rasterio.open(out_path, "w", **single_profile) as dst:
                dst.write(arr_out, 1)
        logger.info("Saved %d index rasters to %s", len(indices), save_dir)

    return indices


def indices_to_feature_array(indices: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Stack index arrays into a 2D feature matrix of shape (H*W, n_indices).
    NaN values are preserved for later masking.
    """
    arrays = list(indices.values())
    H, W = arrays[0].shape
    matrix = np.stack(arrays, axis=-1).reshape(-1, len(arrays))  # (H*W, n)
    return matrix
