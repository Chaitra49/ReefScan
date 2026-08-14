"""
ReefScan India - Feature Extraction Module
Computes the full feature vector per pixel as described in Section 5:
  - Raw spectral bands (13)
  - Spectral indices (6-7)
  - GLCM texture features (8)
  - Temporal features: mean, anomaly, YoY change, trend slope (4-8)
  - Ancillary: depth, SST, distance-to-shore (optional)

Total: ~34-40 features per pixel.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from skimage.feature import graycomatrix, graycoprops

from reefscan import config
from reefscan.indices import compute_all_indices

logger = logging.getLogger(__name__)


# ─── GLCM Texture Features ────────────────────────────────────────────────────

def _quantize_band(band: np.ndarray, n_levels: int = 64) -> np.ndarray:
    """
    Quantize a float reflectance band to uint8 range [0, n_levels-1] for GLCM.
    NaN pixels are replaced with 0.
    """
    band = np.nan_to_num(band, nan=0.0)
    vmin, vmax = band.min(), band.max()
    if vmax - vmin < 1e-9:
        return np.zeros_like(band, dtype=np.uint8)
    scaled = (band - vmin) / (vmax - vmin) * (n_levels - 1)
    return scaled.astype(np.uint8)


def compute_glcm_features(
    band: np.ndarray,
    window_size: int = config.GLCM_WINDOW_SIZE,
    distances: List[int] = None,
    angles: List[float] = None,
    n_levels: int = 64,
) -> Dict[str, np.ndarray]:
    """
    Compute per-pixel GLCM texture features using a sliding window approach.

    Features computed: contrast, dissimilarity, homogeneity, energy,
    correlation, entropy (+ mean and std of local window).

    Parameters
    ----------
    band : np.ndarray  shape (H, W)  float reflectance
    window_size : int  side length of sliding window (must be odd)
    distances, angles : lists for GLCM computation

    Returns
    -------
    dict mapping feature name -> np.ndarray (H, W)
    """
    distances = distances or config.GLCM_DISTANCES
    angles = angles or [a * np.pi / 4 for a in config.GLCM_ANGLES]

    H, W = band.shape
    half = window_size // 2

    quant = _quantize_band(band, n_levels)

    # Output arrays
    feats = {name: np.zeros((H, W), dtype=np.float32)
             for name in ["contrast", "dissimilarity", "homogeneity",
                          "energy", "correlation", "entropy",
                          "local_mean", "local_std"]}

    for r in range(half, H - half):
        for c in range(half, W - half):
            patch = quant[r - half:r + half + 1, c - half:c + half + 1]

            # Local mean and std (fast, from raw float band)
            float_patch = band[r - half:r + half + 1, c - half:c + half + 1]
            feats["local_mean"][r, c] = np.nanmean(float_patch)
            feats["local_std"][r, c] = np.nanstd(float_patch)

            # GLCM properties
            glcm = graycomatrix(
                patch,
                distances=distances,
                angles=angles,
                levels=n_levels,
                symmetric=True,
                normed=True,
            )
            feats["contrast"][r, c] = graycoprops(glcm, "contrast").mean()
            feats["dissimilarity"][r, c] = graycoprops(glcm, "dissimilarity").mean()
            feats["homogeneity"][r, c] = graycoprops(glcm, "homogeneity").mean()
            feats["energy"][r, c] = graycoprops(glcm, "energy").mean()
            feats["correlation"][r, c] = graycoprops(glcm, "correlation").mean()

            # Entropy from GLCM probability matrix
            p = glcm[:, :, 0, 0]
            p_safe = np.where(p > 0, p, 1e-10)
            feats["entropy"][r, c] = -np.sum(p_safe * np.log2(p_safe))

    return feats


def compute_glcm_for_stack(
    stack: np.ndarray,
    bands_for_texture: Optional[List[int]] = None,
) -> np.ndarray:
    """
    Compute GLCM texture features for selected bands in a multi-band stack.

    Parameters
    ----------
    stack : np.ndarray  shape (13, H, W)
    bands_for_texture : list of band indices (0-based). Defaults to B02, B03, B04.

    Returns
    -------
    np.ndarray  shape (8, H, W)  — averaged texture features across chosen bands
    """
    if bands_for_texture is None:
        # Use visible bands (B02=1, B03=2, B04=3 in 0-indexed stack)
        bands_for_texture = [
            config.BAND_INDEX["B02"],
            config.BAND_INDEX["B03"],
            config.BAND_INDEX["B04"],
        ]

    texture_names = ["contrast", "dissimilarity", "homogeneity",
                     "energy", "correlation", "entropy",
                     "local_mean", "local_std"]
    H, W = stack.shape[1], stack.shape[2]

    # Accumulate across selected bands then average
    accumulated = {n: np.zeros((H, W), dtype=np.float32) for n in texture_names}

    for b_idx in bands_for_texture:
        logger.debug("Computing GLCM for band index %d ...", b_idx)
        feats = compute_glcm_features(stack[b_idx])
        for n in texture_names:
            accumulated[n] += feats[n]

    n_bands = len(bands_for_texture)
    result = np.stack(
        [accumulated[n] / n_bands for n in texture_names],
        axis=0,
    )  # (8, H, W)
    return result


# ─── Temporal Feature Computation ─────────────────────────────────────────────

def compute_temporal_features(
    index_time_series: Dict[str, List[Tuple[str, np.ndarray]]],
) -> np.ndarray:
    """
    Compute temporal statistics across a list of (date, array) pairs for each index.

    Features per index:
      - seasonal_mean: Mean over all dates
      - anomaly_score: Deviation from 8-year mean (last value minus mean)
      - yoy_change: Year-over-year change (last year mean minus prior year mean)
      - trend_slope: Linear slope over all years (positive = degradation)

    Parameters
    ----------
    index_time_series : dict
        Keys are index names (e.g. 'NDCI').
        Values are lists of (date_str 'YYYYMMDD', array) tuples, sorted by date.

    Returns
    -------
    np.ndarray  shape (4 * n_indices, H, W)
    """
    temporal_arrays = []

    for index_name, date_arrays in index_time_series.items():
        if not date_arrays:
            continue

        dates, arrays = zip(*date_arrays)
        stack = np.stack(arrays, axis=0)  # (T, H, W)

        # Seasonal mean
        mean = np.nanmean(stack, axis=0)

        # Anomaly: last observation vs. all-time mean
        anomaly = stack[-1] - mean

        # Year-over-year change: last year annual mean vs. previous year
        years = [int(d[:4]) for d in dates]
        unique_years = sorted(set(years))
        if len(unique_years) >= 2:
            last_yr = unique_years[-1]
            prev_yr = unique_years[-2]
            last_mask = np.array([y == last_yr for y in years])
            prev_mask = np.array([y == prev_yr for y in years])
            last_mean = np.nanmean(stack[last_mask], axis=0) if last_mask.any() else mean
            prev_mean = np.nanmean(stack[prev_mask], axis=0) if prev_mask.any() else mean
            yoy = last_mean - prev_mean
        else:
            yoy = np.zeros_like(mean)

        # Trend slope (linear regression per pixel over time)
        T = stack.shape[0]
        x = np.arange(T, dtype=np.float32)
        x_mean = x.mean()
        x_var = ((x - x_mean) ** 2).sum()
        if x_var > 0:
            # Vectorised slope computation: slope = Cov(x, y) / Var(x)
            y_mean = np.nanmean(stack, axis=0)  # (H, W)
            xy_cov = np.nansum(
                (x[:, None, None] - x_mean) * (stack - y_mean[None]),
                axis=0,
            )
            slope = xy_cov / x_var
        else:
            slope = np.zeros_like(mean)

        for feat in [mean, anomaly, yoy, slope]:
            temporal_arrays.append(feat)
        logger.debug("Temporal features computed for index: %s", index_name)

    if not temporal_arrays:
        raise ValueError("No temporal data provided to compute_temporal_features.")

    return np.stack(temporal_arrays, axis=0)  # (4*n_indices, H, W)


# ─── Full Feature Stack ────────────────────────────────────────────────────────

def build_feature_stack(
    stack_path: Path,
    indices: Optional[Dict[str, np.ndarray]] = None,
    water_mask: Optional[np.ndarray] = None,
    temporal_features: Optional[np.ndarray] = None,
    ancillary: Optional[Dict[str, np.ndarray]] = None,
    include_texture: bool = True,
    save_path: Optional[Path] = None,
) -> Tuple[np.ndarray, dict]:
    """
    Assemble the complete per-pixel feature raster (34-40 bands) for ML input.

    Layer order:
      [0:13]   Raw spectral bands (B01-B12, B8A)
      [13:20]  Spectral indices (NDWI, NDCI, TI, NDTI, SWIR, NDVI, DII)
      [20:28]  GLCM texture features (if include_texture=True)
      [28:32+] Temporal features (if provided)
      [...   ] Ancillary features (if provided)

    Parameters
    ----------
    stack_path : Path
        Path to 13-band processed GeoTIFF.
    indices : dict, optional
        Pre-computed spectral indices. If None, computed on the fly.
    water_mask : np.ndarray, optional
        Bool array; used to zero out land pixels.
    temporal_features : np.ndarray, optional
        Shape (n_temp_features, H, W).
    ancillary : dict, optional
        Extra feature arrays keyed by name.
    include_texture : bool
        Whether to compute GLCM texture features (slow for large images).
    save_path : Path, optional
        If provided, save the feature stack as a GeoTIFF.

    Returns
    -------
    feature_stack : np.ndarray  shape (n_features, H, W)
    profile : dict  rasterio profile
    """
    logger.info("Building feature stack for %s ...", stack_path.name)

    with rasterio.open(stack_path) as src:
        raw_bands = src.read().astype(np.float32)  # (13, H, W)
        profile = src.profile

    H, W = raw_bands.shape[1], raw_bands.shape[2]
    layers = [raw_bands]  # start with 13 raw bands

    # Spectral indices
    if indices is None:
        indices = compute_all_indices(stack_path, water_mask=water_mask)

    idx_stack = np.stack(list(indices.values()), axis=0)  # (n_idx, H, W)
    idx_stack = np.nan_to_num(idx_stack, nan=0.0)
    layers.append(idx_stack)

    # GLCM texture
    if include_texture:
        logger.info("Computing GLCM texture features (may take a while) ...")
        texture = compute_glcm_for_stack(raw_bands)  # (8, H, W)
        layers.append(texture)

    # Temporal features
    if temporal_features is not None:
        temp_clean = np.nan_to_num(temporal_features, nan=0.0)
        layers.append(temp_clean)

    # Ancillary features
    if ancillary:
        for name, arr in ancillary.items():
            anc = np.nan_to_num(arr, nan=0.0).astype(np.float32)
            if anc.ndim == 2:
                anc = anc[np.newaxis]  # (1, H, W)
            layers.append(anc)

    feature_stack = np.concatenate(layers, axis=0)  # (n_features, H, W)

    # Apply water mask — set land pixel features to 0
    if water_mask is not None:
        mask_3d = water_mask[np.newaxis].repeat(feature_stack.shape[0], axis=0)
        feature_stack = np.where(mask_3d, feature_stack, 0.0)

    logger.info(
        "Feature stack shape: %s  (%.1f MB)",
        feature_stack.shape,
        feature_stack.nbytes / 1e6,
    )

    # Save
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        out_profile = profile.copy()
        out_profile.update({
            "count": feature_stack.shape[0],
            "dtype": "float32",
            "nodata": 0.0,
            "compress": "lzw",
        })
        with rasterio.open(save_path, "w", **out_profile) as dst:
            dst.write(feature_stack)
        logger.info("Feature stack saved: %s", save_path)

    return feature_stack, profile


def flatten_for_ml(
    feature_stack: np.ndarray,
    water_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reshape a (n_features, H, W) feature stack into a 2D (n_pixels, n_features)
    array for scikit-learn.

    Parameters
    ----------
    feature_stack : np.ndarray  (n_features, H, W)
    water_mask : np.ndarray  (H, W) bool, optional
        If provided, only water pixels are returned (and their flat indices).

    Returns
    -------
    X : np.ndarray  (n_valid_pixels, n_features)
    valid_indices : np.ndarray  1D flat indices of valid pixels (for reconstruction)
    """
    n_features, H, W = feature_stack.shape
    flat = feature_stack.reshape(n_features, -1).T  # (H*W, n_features)

    if water_mask is not None:
        valid = water_mask.flatten()
        return flat[valid], np.where(valid)[0]
    else:
        return flat, np.arange(H * W)


def reconstruct_map(
    predictions: np.ndarray,
    valid_indices: np.ndarray,
    shape: Tuple[int, int],
    fill_value: int = -1,
) -> np.ndarray:
    """
    Reconstruct a 2D prediction map from flattened predictions.

    Parameters
    ----------
    predictions : np.ndarray  1D array of class labels
    valid_indices : np.ndarray  flat indices where predictions should go
    shape : (H, W)
    fill_value : int  value for masked-out (land) pixels

    Returns
    -------
    np.ndarray  shape (H, W) int
    """
    H, W = shape
    result = np.full(H * W, fill_value, dtype=np.int8)
    result[valid_indices] = predictions
    return result.reshape(H, W)
