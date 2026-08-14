"""
ReefScan India - Prediction / Inference Module
Runs trained ML models on new Sentinel-2 scenes to produce per-pixel
coral reef health classification maps.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio

from reefscan import config
from reefscan.features import (
    build_feature_stack,
    flatten_for_ml,
    reconstruct_map,
)
from reefscan.preprocess import apply_water_mask
from reefscan.train import load_model

logger = logging.getLogger(__name__)


def predict_scene(
    stack_path: Path,
    site_name: str,
    model_type: str = "rf",
    model=None,
    include_texture: bool = False,
    save_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, dict]:
    """
    Run the trained classifier on a single preprocessed scene (stack GeoTIFF).

    Parameters
    ----------
    stack_path : Path
        Preprocessed 13-band GeoTIFF for one scene.
    site_name : str
        Used to load the correct model if `model` is None.
    model_type : str
        'rf' or 'xgb'.
    model : optional
        Pre-loaded model object. If None, loads from disk.
    include_texture : bool
        Whether texture features were used during training.
    save_dir : Path, optional
        Directory to save the output classification GeoTIFF.

    Returns
    -------
    prediction_map : np.ndarray  shape (H, W)  integer class codes
    profile : dict  rasterio profile for saving
    """
    if model is None:
        model = load_model(site_name, model_type)

    # Build water mask
    water_mask = apply_water_mask(stack_path)

    # Build feature stack
    feature_stack, profile = build_feature_stack(
        stack_path,
        water_mask=water_mask,
        include_texture=include_texture,
    )

    H, W = feature_stack.shape[1], feature_stack.shape[2]

    # Flatten to (n_valid_pixels, n_features)
    X, valid_indices = flatten_for_ml(feature_stack, water_mask=water_mask)

    # Handle NaN by replacing with 0
    X = np.nan_to_num(X, nan=0.0)

    if len(X) == 0:
        logger.warning("No valid water pixels found in %s", stack_path.name)
        return np.full((H, W), -1, dtype=np.int8), profile

    logger.info("Running inference on %d pixels ...", len(X))
    predictions = model.predict(X).astype(np.int8)

    # Reconstruct the 2D map
    pred_map = reconstruct_map(predictions, valid_indices, shape=(H, W), fill_value=-1)

    # Optionally save as GeoTIFF
    if save_dir is not None:
        _save_prediction_map(pred_map, profile, stack_path, site_name, save_dir)

    return pred_map, profile


def predict_all_scenes(
    stack_paths: List[Path],
    site_name: str,
    model_type: str = "rf",
    include_texture: bool = False,
    save_dir: Optional[Path] = None,
) -> List[Tuple[str, np.ndarray]]:
    """
    Run inference on a list of scene stacks for a site.

    Returns
    -------
    list of (date_str, prediction_map) tuples
    """
    from reefscan.download import parse_scene_date

    model = load_model(site_name, model_type)
    results = []

    for sp in stack_paths:
        date_str = _extract_date_from_stack_name(sp)
        logger.info("Predicting %s | %s ...", site_name, date_str)
        try:
            pred_map, profile = predict_scene(
                sp, site_name,
                model=model,
                model_type=model_type,
                include_texture=include_texture,
                save_dir=save_dir,
            )
            results.append((date_str, pred_map))
        except Exception as e:
            logger.error("Prediction failed for %s: %s", sp.name, e)

    logger.info("Inference complete for %s: %d scenes.", site_name, len(results))
    return results


def predict_probabilities(
    stack_path: Path,
    site_name: str,
    model_type: str = "rf",
    model=None,
    include_texture: bool = False,
) -> Tuple[np.ndarray, list]:
    """
    Return class probability maps (n_classes, H, W) and class names.
    Only works for models that support predict_proba (e.g. Random Forest).
    """
    if model is None:
        model = load_model(site_name, model_type)

    if not hasattr(model, "predict_proba"):
        raise ValueError(f"Model type '{model_type}' does not support predict_proba.")

    water_mask = apply_water_mask(stack_path)
    feature_stack, profile = build_feature_stack(
        stack_path, water_mask=water_mask, include_texture=include_texture
    )
    H, W = feature_stack.shape[1], feature_stack.shape[2]

    X, valid_indices = flatten_for_ml(feature_stack, water_mask=water_mask)
    X = np.nan_to_num(X, nan=0.0)

    proba = model.predict_proba(X)  # (n_valid, n_classes)
    n_classes = proba.shape[1]

    prob_maps = np.zeros((n_classes, H * W), dtype=np.float32)
    prob_maps[:, valid_indices] = proba.T
    prob_maps = prob_maps.reshape(n_classes, H, W)

    class_names = [config.CLASSES.get(i, str(i)) for i in range(n_classes)]
    return prob_maps, class_names


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _extract_date_from_stack_name(stack_path: Path) -> str:
    """Extract date string from a stack filename like 'agatti_20160315_stack.tif'."""
    parts = stack_path.stem.split("_")
    for part in parts:
        if len(part) == 8 and part.isdigit():
            return part
    return "unknown"


def _save_prediction_map(
    pred_map: np.ndarray,
    profile: dict,
    stack_path: Path,
    site_name: str,
    save_dir: Path,
) -> Path:
    """Save a prediction map as a GeoTIFF."""
    save_dir.mkdir(parents=True, exist_ok=True)
    date_str = _extract_date_from_stack_name(stack_path)
    out_path = save_dir / f"{site_name}_{date_str}_prediction.tif"

    out_profile = profile.copy()
    out_profile.update({
        "driver": "GTiff",
        "dtype": "int8",
        "count": 1,
        "nodata": -1,
        "compress": "lzw",
    })

    with rasterio.open(out_path, "w", **out_profile) as dst:
        dst.write(pred_map.astype(np.int8), 1)

    logger.info("Prediction map saved: %s", out_path.name)
    return out_path


def compute_class_statistics(
    prediction_map: np.ndarray,
    pixel_area_m2: float = 100.0,
) -> Dict[str, float]:
    """
    Compute area (km2) and percentage cover for each class in a prediction map.

    Parameters
    ----------
    prediction_map : np.ndarray  shape (H, W) int
    pixel_area_m2 : float  area of one pixel in m2 (10m x 10m = 100 m2 default)

    Returns
    -------
    dict mapping class_name -> {'pixels': int, 'area_km2': float, 'pct': float}
    """
    total_valid = np.sum(prediction_map >= 0)
    stats = {}

    for code, name in config.CLASSES.items():
        count = int(np.sum(prediction_map == code))
        area_km2 = count * pixel_area_m2 / 1e6
        pct = 100.0 * count / total_valid if total_valid > 0 else 0.0
        stats[name] = {"pixels": count, "area_km2": round(area_km2, 4), "pct": round(pct, 2)}

    return stats
