"""
ReefScan India - Model Training Module
Trains a Random Forest (default) or XGBoost classifier on labeled pixel samples
extracted from feature stacks, then saves the model and accuracy reports.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
from rasterio.features import rasterize
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from reefscan import config
from reefscan.features import flatten_for_ml

logger = logging.getLogger(__name__)


# ─── Label extraction from GeoJSON polygons ───────────────────────────────────

def extract_training_samples(
    feature_stack_path: Path,
    label_path: Path,
    label_column: str = "class",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract pixel-wise training samples from a GeoJSON/Shapefile label file
    by rasterizing the polygons onto the feature stack grid.

    Parameters
    ----------
    feature_stack_path : Path
        Path to a feature stack GeoTIFF (n_features, H, W).
    label_path : Path
        Path to GeoJSON or Shapefile with training polygons.
        Must contain a column named `label_column` with class names.
    label_column : str
        Column in the vector file containing class name strings.

    Returns
    -------
    X : np.ndarray  (n_samples, n_features)
    y : np.ndarray  (n_samples,)  integer class codes
    """
    labels_gdf = gpd.read_file(label_path)

    with rasterio.open(feature_stack_path) as src:
        feature_array = src.read().astype(np.float32)  # (n_feat, H, W)
        transform = src.transform
        crs = src.crs
        shape = (src.height, src.width)

    # Reproject labels to match the raster CRS
    if labels_gdf.crs != crs:
        labels_gdf = labels_gdf.to_crs(crs)

    # Build integer encoding for class names
    class_names = labels_gdf[label_column].unique().tolist()
    name_to_int = {name: i for i, name in enumerate(sorted(class_names))}
    logger.info("Training classes: %s", name_to_int)

    # Rasterize polygons
    shapes = [
        (geom, name_to_int[cls])
        for geom, cls in zip(labels_gdf.geometry, labels_gdf[label_column])
    ]
    label_raster = rasterize(
        shapes,
        out_shape=shape,
        transform=transform,
        fill=-1,         # background = -1 (unlabeled)
        dtype=np.int8,
    )

    # Extract labeled pixels
    valid = label_raster >= 0
    flat_features = feature_array.reshape(feature_array.shape[0], -1).T  # (H*W, n_feat)
    flat_labels = label_raster.flatten()

    X = flat_features[valid.flatten()]
    y = flat_labels[valid.flatten()]

    logger.info(
        "Extracted %d labeled samples across %d classes.",
        len(y), len(np.unique(y)),
    )

    # Save integer-to-name mapping alongside
    mapping_path = label_path.parent / (label_path.stem + "_class_mapping.json")
    with open(mapping_path, "w") as f:
        json.dump({v: k for k, v in name_to_int.items()}, f, indent=2)

    return X, y


def load_training_data_from_csv(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load pre-extracted training data from a CSV file.
    The last column is expected to be the integer label 'class_id'.
    """
    df = pd.read_csv(csv_path)
    y = df["class_id"].values.astype(np.int8)
    X = df.drop(columns=["class_id"]).values.astype(np.float32)
    logger.info("Loaded %d samples with %d features from %s", len(y), X.shape[1], csv_path.name)
    return X, y


# ─── Model training ───────────────────────────────────────────────────────────

def train_random_forest(
    X: np.ndarray,
    y: np.ndarray,
    params: Optional[dict] = None,
) -> RandomForestClassifier:
    """
    Train a Random Forest classifier.

    Parameters
    ----------
    X : np.ndarray  (n_samples, n_features)
    y : np.ndarray  (n_samples,)  integer labels
    params : dict, optional  RF hyperparameters (defaults to config.RF_PARAMS)

    Returns
    -------
    Trained RandomForestClassifier
    """
    params = params or config.RF_PARAMS
    model = RandomForestClassifier(**params)
    logger.info("Training Random Forest with %d samples, %d features ...", *X.shape)
    model.fit(X, y)
    logger.info("Training complete. OOB score: %.4f", model.oob_score_
                if hasattr(model, "oob_score_") else float("nan"))
    return model


def train_xgboost(
    X: np.ndarray,
    y: np.ndarray,
    params: Optional[dict] = None,
) -> object:
    """Train an XGBoost classifier."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        raise ImportError("xgboost not installed. Run: pip install xgboost")

    params = {k: v for k, v in (params or config.XGB_PARAMS).items()}
    model = XGBClassifier(**params)
    logger.info("Training XGBoost with %d samples, %d features ...", *X.shape)
    model.fit(X, y)
    return model


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    class_names: Optional[List[str]] = None,
    report_dir: Optional[Path] = None,
    model_name: str = "model",
) -> Dict:
    """
    Evaluate a trained classifier and optionally save reports.

    Returns
    -------
    dict with 'accuracy', 'classification_report', 'confusion_matrix'
    """
    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    report = classification_report(y, y_pred, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y, y_pred)

    logger.info("Overall accuracy: %.4f", acc)
    logger.info("\n%s", classification_report(y, y_pred, target_names=class_names))

    results = {
        "accuracy": float(acc),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }

    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        # Save JSON report
        report_path = report_dir / f"{model_name}_report.json"
        with open(report_path, "w") as f:
            json.dump(results, f, indent=2)
        # Save confusion matrix CSV
        if class_names:
            cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
        else:
            cm_df = pd.DataFrame(cm)
        cm_df.to_csv(report_dir / f"{model_name}_confusion_matrix.csv")
        logger.info("Reports saved to %s", report_dir)

    return results


def cross_validate(
    model_class,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    params: Optional[dict] = None,
) -> List[float]:
    """
    Stratified k-fold cross-validation. Returns per-fold accuracy scores.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                          random_state=config.RANDOM_STATE)
    params = params or config.RF_PARAMS
    scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        model = model_class(**params)
        model.fit(X[train_idx], y[train_idx])
        acc = accuracy_score(y[val_idx], model.predict(X[val_idx]))
        scores.append(acc)
        logger.info("Fold %d / %d — accuracy: %.4f", fold, n_splits, acc)

    logger.info("Mean CV accuracy: %.4f ± %.4f", np.mean(scores), np.std(scores))
    return scores


# ─── Feature importance ───────────────────────────────────────────────────────

def plot_feature_importance(
    model: RandomForestClassifier,
    feature_names: List[str],
    top_n: int = 20,
    save_path: Optional[Path] = None,
) -> None:
    """Bar chart of the top N feature importances from a Random Forest."""
    import matplotlib.pyplot as plt

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    names = [feature_names[i] for i in indices]
    values = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(top_n), values[::-1], color="#00CC66")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(names[::-1])
    ax.set_xlabel("Feature Importance (Gini)")
    ax.set_title("Top Feature Importances — ReefScan Random Forest")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Feature importance plot saved: %s", save_path)
    plt.close(fig)


# ─── Model persistence ────────────────────────────────────────────────────────

def save_model(model, site_name: str, model_type: str = "rf") -> Path:
    """Save a trained model to config.MODELS_DIR as a .pkl file."""
    model_path = config.MODELS_DIR / f"{site_name}_{model_type}.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Model saved: %s", model_path)
    return model_path


def load_model(site_name: str, model_type: str = "rf"):
    """Load a trained model from config.MODELS_DIR."""
    model_path = config.MODELS_DIR / f"{site_name}_{model_type}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"No model found at {model_path}")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    logger.info("Model loaded: %s", model_path)
    return model


# ─── High-level training entry point ─────────────────────────────────────────

def run_training(
    site_name: str,
    feature_stack_paths: List[Path],
    label_path: Path,
    model_type: str = "rf",
    run_cv: bool = False,
) -> Tuple[object, Dict]:
    """
    Full training pipeline for a site:
      1. Extract training samples from all available feature stacks
      2. Train model
      3. Evaluate on hold-out split
      4. Save model and reports

    Returns
    -------
    (model, evaluation_results)
    """
    all_X, all_y = [], []

    for fsp in feature_stack_paths:
        try:
            X, y = extract_training_samples(fsp, label_path)
            all_X.append(X)
            all_y.append(y)
        except Exception as e:
            logger.error("Failed to extract samples from %s: %s", fsp.name, e)

    if not all_X:
        raise RuntimeError("No training data could be extracted.")

    X = np.vstack(all_X)
    y = np.concatenate(all_y)

    # Remove NaN features
    nan_mask = ~np.isnan(X).any(axis=1)
    X, y = X[nan_mask], y[nan_mask]
    logger.info("Final training set: %d samples, %d features.", *X.shape)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    # Select and train model
    if model_type == "xgb":
        model = train_xgboost(X_train, y_train)
    else:
        model = train_random_forest(X_train, y_train)

    # Optional cross-validation
    if run_cv:
        cross_validate(
            RandomForestClassifier if model_type == "rf" else None,
            X, y,
        )

    # Evaluate
    class_names = [config.CLASSES.get(i, str(i)) for i in sorted(np.unique(y))]
    results = evaluate_model(
        model, X_test, y_test,
        class_names=class_names,
        report_dir=config.REPORTS_DIR,
        model_name=f"{site_name}_{model_type}",
    )

    # Save
    save_model(model, site_name, model_type)

    return model, results
