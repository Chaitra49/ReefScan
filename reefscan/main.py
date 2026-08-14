"""
ReefScan India - Main Pipeline Orchestrator
Runs the complete end-to-end pipeline as described in Section 7 of the guide:
  1. Load configuration / AOI
  2. Search & download Sentinel-2 scenes
  3. Preprocess (crop, resample, mask)
  4. Compute spectral indices
  5. Extract features (bands + indices + texture + temporal)
  6. Train ML model (if labels available)
  7. Predict on all scenes
  8. Visualize results

Usage
-----
Run via the CLI entry point defined in setup.py, or directly:

  python -m reefscan.main --site agatti --start-year 2016 --end-year 2024

Or import and call programmatically:

  from reefscan.main import run_pipeline
  run_pipeline("agatti", 2016, 2024)
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from reefscan import config
from reefscan.download import list_local_scenes, search_scenes, download_scenes
from reefscan.preprocess import preprocess_site, apply_water_mask
from reefscan.indices import compute_all_indices
from reefscan.features import build_feature_stack, flatten_for_ml
from reefscan.predict import (
    predict_all_scenes,
    compute_class_statistics,
    _extract_date_from_stack_name,
)
from reefscan.train import run_training, load_model
from reefscan.visualize import generate_all_figures

# ─── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=config.LOG_LEVEL,
    format=config.LOG_FORMAT,
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(config.OUTPUTS_DIR / "reefscan.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)


# ─── Pipeline steps ───────────────────────────────────────────────────────────

def step_download(site_name: str, start_year: int, end_year: int) -> List[Path]:
    """Step 2-4: Search and download Sentinel-2 scenes."""
    logger.info("=== STEP: Download Sentinel-2 Data ===")

    # Check for local scenes first (avoid re-downloading)
    local = list_local_scenes(site_name)
    if local:
        logger.info("Found %d local scenes for %s — skipping download.", len(local), site_name)
        return local

    products = search_scenes(site_name, start_year, end_year)
    if not products:
        logger.warning("No scenes found for %s %d-%d.", site_name, start_year, end_year)
        return []

    safe_dirs = download_scenes(products)
    return safe_dirs


def step_preprocess(site_name: str, safe_dirs: List[Path]) -> List[Path]:
    """Step 5-7: Preprocess scenes into analysis-ready stacks."""
    logger.info("=== STEP: Preprocess Scenes ===")

    # Also pick up any already-preprocessed stacks
    stack_dir = config.PROCESSED_DIR / site_name
    existing = sorted(stack_dir.glob("*_stack.tif")) if stack_dir.exists() else []
    if existing and not safe_dirs:
        logger.info("Using %d existing stacks for %s.", len(existing), site_name)
        return existing

    stacks = preprocess_site(site_name, safe_dirs)

    # Re-scan directory after processing
    all_stacks = sorted((config.PROCESSED_DIR / site_name).glob("*_stack.tif"))
    return all_stacks


def step_compute_indices(
    site_name: str,
    stack_paths: List[Path],
) -> Dict[str, Dict]:
    """Step 8: Compute spectral indices for each scene."""
    logger.info("=== STEP: Compute Spectral Indices ===")

    indices_dir = config.PROCESSED_DIR / site_name / "indices"
    scene_indices: Dict[str, Dict] = {}  # date_str -> {index_name: array}

    for sp in stack_paths:
        date_str = _extract_date_from_stack_name(sp)
        water_mask = apply_water_mask(sp)
        scene_save_dir = indices_dir / date_str

        indices = compute_all_indices(
            sp,
            water_mask=water_mask,
            save_dir=scene_save_dir,
        )
        scene_indices[date_str] = indices
        logger.info("Indices computed for %s | %s", site_name, date_str)

    return scene_indices


def step_build_features(
    site_name: str,
    stack_paths: List[Path],
    include_texture: bool = False,
) -> List[Path]:
    """Step 9-10: Build the full feature stacks (save to features dir)."""
    logger.info("=== STEP: Build Feature Stacks ===")

    feat_dir = config.FEATURES_DIR / site_name
    feat_paths = []

    for sp in stack_paths:
        date_str = _extract_date_from_stack_name(sp)
        feat_path = feat_dir / f"{site_name}_{date_str}_features.tif"

        if feat_path.exists():
            logger.info("Feature stack already exists: %s — skipping.", feat_path.name)
            feat_paths.append(feat_path)
            continue

        water_mask = apply_water_mask(sp)
        _, profile = build_feature_stack(
            sp,
            water_mask=water_mask,
            include_texture=include_texture,
            save_path=feat_path,
        )
        feat_paths.append(feat_path)

    return feat_paths


def step_train(
    site_name: str,
    feature_paths: List[Path],
    model_type: str = "rf",
) -> Optional[object]:
    """Step 11-12: Train classifier if labels are available."""
    logger.info("=== STEP: Train ML Model ===")

    label_path = config.LABELS_DIR / f"{site_name}_labels.geojson"
    if not label_path.exists():
        # Also try shapefile format
        label_path = config.LABELS_DIR / f"{site_name}_labels.shp"

    if not label_path.exists():
        logger.warning(
            "No label file found for %s at %s. Skipping training.\n"
            "To train the model, place a labeled polygon file at:\n  %s",
            site_name, label_path, config.LABELS_DIR,
        )
        return None

    logger.info("Training model for %s using labels: %s", site_name, label_path)
    model, results = run_training(
        site_name,
        feature_paths,
        label_path,
        model_type=model_type,
    )
    logger.info("Training complete. Accuracy: %.4f", results["accuracy"])
    return model


def step_predict(
    site_name: str,
    stack_paths: List[Path],
    model_type: str = "rf",
    include_texture: bool = False,
) -> List[Tuple[str, object]]:
    """Step 13: Run inference on all scenes."""
    logger.info("=== STEP: Generate Prediction Maps ===")

    model_path = config.MODELS_DIR / f"{site_name}_{model_type}.pkl"
    if not model_path.exists():
        logger.warning(
            "No trained model found for %s. Cannot predict. "
            "Run training first (requires label file).",
            site_name,
        )
        return []

    results = predict_all_scenes(
        stack_paths,
        site_name,
        model_type=model_type,
        include_texture=include_texture,
        save_dir=config.MAPS_DIR / site_name,
    )
    return results


def step_visualize(
    site_name: str,
    prediction_results: List[Tuple[str, object]],
    scene_indices: Dict[str, Dict],
    prediction_stats: Dict[int, Dict],
) -> None:
    """Step 14: Generate all output figures."""
    logger.info("=== STEP: Generate Figures ===")

    # Build index time-series structure for visualize module
    index_timeseries: Dict[str, List] = {}
    for date_str, indices in scene_indices.items():
        for idx_name, arr in indices.items():
            if idx_name not in index_timeseries:
                index_timeseries[idx_name] = []
            import numpy as np
            mean_val = float(np.nanmean(arr))
            index_timeseries[idx_name].append((date_str, mean_val))

    generate_all_figures(
        site_name,
        prediction_results,
        index_timeseries,
        prediction_stats,
    )


# ─── Main pipeline function ───────────────────────────────────────────────────

def run_pipeline(
    site_name: str,
    start_year: int = config.START_YEAR,
    end_year: int = config.END_YEAR,
    model_type: str = "rf",
    include_texture: bool = False,
    skip_download: bool = False,
) -> None:
    """
    Execute the full ReefScan pipeline for a given site.

    Parameters
    ----------
    site_name : str
        One of the keys in config.SITES.
    start_year : int
    end_year : int
    model_type : str  'rf' (Random Forest) or 'xgb' (XGBoost)
    include_texture : bool
        Enable GLCM texture feature computation (slow; recommended for small AOIs).
    skip_download : bool
        Skip downloading and use only locally available scenes.
    """
    if site_name not in config.SITES:
        raise ValueError(
            f"Unknown site '{site_name}'. "
            f"Available sites: {list(config.SITES.keys())}"
        )

    logger.info(
        "============================================================\n"
        "  ReefScan India Pipeline\n"
        "  Site: %s | Years: %d-%d | Model: %s\n"
        "============================================================",
        site_name, start_year, end_year, model_type,
    )

    # Step 1: Download
    if skip_download:
        safe_dirs = []
    else:
        safe_dirs = step_download(site_name, start_year, end_year)

    # Step 2: Preprocess
    stack_paths = step_preprocess(site_name, safe_dirs)
    if not stack_paths:
        logger.error(
            "No processed stacks available for %s. "
            "Ensure .SAFE files are present in %s or credentials are set.",
            site_name, config.RAW_DIR,
        )
        return

    # Step 3: Spectral indices
    scene_indices = step_compute_indices(site_name, stack_paths)

    # Step 4: Feature stacks
    feature_paths = step_build_features(site_name, stack_paths, include_texture)

    # Step 5: Training
    step_train(site_name, feature_paths, model_type)

    # Step 6: Prediction
    prediction_results = step_predict(site_name, stack_paths, model_type, include_texture)

    # Step 7: Coverage statistics
    prediction_stats: Dict[int, Dict] = {}
    for date_str, pred_map in prediction_results:
        year = int(date_str[:4]) if len(date_str) >= 4 else 0
        stats = compute_class_statistics(pred_map)
        # Aggregate by year (average percentages)
        if year not in prediction_stats:
            prediction_stats[year] = {cls: [] for cls in config.CLASS_COLORS}
        for cls_name, s in stats.items():
            if cls_name in prediction_stats[year]:
                prediction_stats[year][cls_name].append(s["pct"])

    import numpy as np
    annual_stats = {
        yr: {cls: float(np.mean(vals)) for cls, vals in cls_data.items()}
        for yr, cls_data in prediction_stats.items()
    }

    # Step 8: Visualize
    step_visualize(site_name, prediction_results, scene_indices, annual_stats)

    logger.info(
        "Pipeline complete for %s. Outputs saved to: %s",
        site_name, config.OUTPUTS_DIR,
    )


# ─── CLI entry point ─────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(
        prog="reefscan",
        description="ReefScan India — AI-driven coral reef health monitoring.",
    )
    parser.add_argument(
        "--site", "-s",
        required=True,
        choices=list(config.SITES.keys()),
        help="Target island site to analyse.",
    )
    parser.add_argument(
        "--start-year", type=int, default=config.START_YEAR,
        help=f"Start year (default: {config.START_YEAR}).",
    )
    parser.add_argument(
        "--end-year", type=int, default=config.END_YEAR,
        help=f"End year (default: {config.END_YEAR}).",
    )
    parser.add_argument(
        "--model", choices=["rf", "xgb"], default="rf",
        help="ML model type: rf (Random Forest) or xgb (XGBoost). Default: rf.",
    )
    parser.add_argument(
        "--texture", action="store_true",
        help="Enable GLCM texture feature computation (slow).",
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip downloading and use existing local .SAFE files.",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    run_pipeline(
        site_name=args.site,
        start_year=args.start_year,
        end_year=args.end_year,
        model_type=args.model,
        include_texture=args.texture,
        skip_download=args.skip_download,
    )


if __name__ == "__main__":
    main()
