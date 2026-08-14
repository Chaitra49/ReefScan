"""
ReefScan India - Configuration Module
AOI coordinates, date ranges, cloud thresholds, and all project-wide constants.
"""

import os
from pathlib import Path

# ─── Project Root ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Sub-directories
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
LABELS_DIR = DATA_DIR / "labels"
MODELS_DIR = DATA_DIR / "models"

MAPS_DIR = OUTPUTS_DIR / "maps"
REPORTS_DIR = OUTPUTS_DIR / "reports"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Create all directories on import
for _d in [
    RAW_DIR, PROCESSED_DIR, FEATURES_DIR, LABELS_DIR, MODELS_DIR,
    MAPS_DIR, REPORTS_DIR, FIGURES_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)


# ─── Sentinel-2 Settings ─────────────────────────────────────────────────────
SENTINEL_PLATFORM = "Sentinel-2"
PRODUCT_TYPE = "S2MSI2A"          # Level-2A (atmospherically corrected)
MAX_CLOUD_COVER = 10               # percent
START_YEAR = 2016
END_YEAR = 2024

# Band names at native resolution
BANDS_10M = ["B02", "B03", "B04", "B08"]
BANDS_20M = ["B05", "B06", "B07", "B8A", "B11", "B12"]
BANDS_60M = ["B01", "B09", "B10"]
ALL_BANDS = BANDS_10M + BANDS_20M + BANDS_60M  # 13 total

# Target resolution for analysis
TARGET_RESOLUTION = 10  # metres

# Band index positions in the stacked 13-band feature raster (0-indexed)
BAND_INDEX = {
    "B01": 0,
    "B02": 1,
    "B03": 2,
    "B04": 3,
    "B05": 4,
    "B06": 5,
    "B07": 6,
    "B08": 7,
    "B8A": 8,
    "B09": 9,
    "B10": 10,
    "B11": 11,
    "B12": 12,
}

# ─── Areas of Interest (AOI) ─────────────────────────────────────────────────
# Bounding boxes: [min_lon, min_lat, max_lon, max_lat]
# Each island has a slightly generous buffer around the reef zone.

SITES = {
    # ── Lakshadweep ──
    "agatti": {
        "region": "lakshadweep",
        "bbox": [72.150, 10.800, 72.250, 10.950],   # ~15 km x 15 km
        "sentinel_tile": "42PZT",
        "reef_area_km2": 17,
        "priority": 1,
    },
    "bangaram": {
        "region": "lakshadweep",
        "bbox": [72.250, 10.950, 72.330, 11.050],
        "sentinel_tile": "43PGU",
        "reef_area_km2": 10,
        "priority": 2,
    },
    "kavaratti": {
        "region": "lakshadweep",
        "bbox": [72.600, 10.530, 72.700, 10.630],
        "sentinel_tile": "43PGV",
        "reef_area_km2": 8,
        "priority": 3,
    },
    # ── Andaman & Nicobar ──
    "havelock": {
        "region": "andaman",
        "bbox": [92.920, 11.960, 93.060, 12.080],   # ~20 km x 20 km
        "sentinel_tile": "46QEF",
        "reef_area_km2": 25,
        "priority": 4,
    },
    "neil_island": {
        "region": "andaman",
        "bbox": [92.840, 11.820, 92.930, 11.900],
        "sentinel_tile": "46QDG",
        "reef_area_km2": 8,
        "priority": 5,
    },
    "north_button": {
        "region": "andaman",
        "bbox": [92.980, 12.620, 93.060, 12.700],
        "sentinel_tile": "46QEF",
        "reef_area_km2": 5,
        "priority": 6,
    },
}

# ─── Spectral Index Thresholds ────────────────────────────────────────────────
NDWI_WATER_THRESHOLD = 0.1      # pixels with NDWI > this are water
NDCI_ALGAL_THRESHOLD = 0.2      # NDCI > this indicates algal overgrowth
NDVI_SEAGRASS_THRESHOLD = 0.3   # NDVI > this indicates dense vegetation
TURBIDITY_HIGH_THRESHOLD = 0.15 # TI > this indicates high turbidity

# ─── Machine Learning Settings ────────────────────────────────────────────────
# Classification labels
CLASSES = {
    0: "healthy_coral",
    1: "bleached_coral",
    2: "dead_coral",
    3: "sand",
    4: "algae",
    5: "seagrass",
    6: "deep_water",
}

CLASS_COLORS = {
    "healthy_coral": "#00CC66",
    "bleached_coral": "#FFFFFF",
    "dead_coral": "#8B4513",
    "sand": "#F5DEB3",
    "algae": "#006400",
    "seagrass": "#228B22",
    "deep_water": "#00008B",
}

# Model hyperparameters (Random Forest)
RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 20,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1,
    "class_weight": "balanced",
}

# XGBoost hyperparameters
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
    "eval_metric": "mlogloss",
}

TEST_SIZE = 0.2
RANDOM_STATE = 42

# ─── GLCM Texture Settings ────────────────────────────────────────────────────
GLCM_WINDOW_SIZE = 3    # 3x3 neighbourhood
GLCM_DISTANCES = [1]
GLCM_ANGLES = [0]       # 0 degrees (horizontal)

# ─── Copernicus / SentinelHub credentials ─────────────────────────────────────
# Set these as environment variables or fill in directly (do not commit secrets).
COPERNICUS_USER = os.environ.get("COPERNICUS_USER", "")
COPERNICUS_PASSWORD = os.environ.get("COPERNICUS_PASSWORD", "")
# NOTE: apihub.copernicus.eu (the old Copernicus Open Access Hub / SciHub)
# was shut down at the end of October 2023. download.py now talks directly
# to the Copernicus Data Space Ecosystem (dataspace.copernicus.eu) instead,
# so this URL is no longer used, but is kept here for reference.
COPERNICUS_API_URL_DEPRECATED = "https://apihub.copernicus.eu/apihub"

# ─── Logging ─────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"