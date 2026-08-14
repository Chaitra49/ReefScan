# ReefScan India
**AI-Driven Coral Reef Health Monitoring System**  
Sentinel-2 · Spectral Indices · Machine Learning · 2016–2024

---

## Overview

ReefScan India monitors coral reef health across Indian reef systems using:
- **Sentinel-2** satellite imagery (10 m resolution, 5-day revisit)
- Six **spectral indices** (NDWI, NDCI, TI, SWIR Ratio, NDVI, DII)
- **34–40 features per pixel** (spectral + texture + temporal + ancillary)
- **Random Forest / XGBoost** classification into 7 health states

Target regions: **Lakshadweep** and **Andaman & Nicobar Islands**  
Time period: **2016–2024** (8-year trend analysis)

---

## Project Structure

```
reefscan/
├── reefscan/
│   ├── config.py        # AOI coordinates, date ranges, constants
│   ├── download.py      # Copernicus API authentication & scene download
│   ├── preprocess.py    # Resampling, cloud masking, AOI cropping
│   ├── indices.py       # NDWI, NDCI, TI, SWIR, NDVI, DII
│   ├── features.py      # GLCM texture + temporal feature extraction
│   ├── train.py         # Random Forest / XGBoost training & evaluation
│   ├── predict.py       # Inference on new images
│   ├── visualize.py     # Maps, time-series plots, comparison charts
│   └── main.py          # Full pipeline orchestrator (CLI entry point)
├── data/
│   ├── raw/             # Downloaded .SAFE folders
│   ├── processed/       # Cropped, resampled, masked rasters
│   ├── features/        # Feature stack GeoTIFFs
│   ├── labels/          # Training polygons (GeoJSON / Shapefile)
│   └── models/          # Trained model .pkl files
├── outputs/
│   ├── maps/            # Prediction maps (GeoTIFF + PNG)
│   ├── reports/         # Accuracy reports, confusion matrices
│   └── figures/         # Publication-ready figures
├── requirements.txt
├── setup.py
└── .env.example
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
# Optional: pip install reefscan-india[xgb]   # for XGBoost support
```

Or install as a package:
```bash
pip install -e .
```

### 2. Set Copernicus credentials

```bash
cp .env.example .env
# Edit .env and add your credentials
# Register free at: https://dataspace.copernicus.eu/
export COPERNICUS_USER=your_username
export COPERNICUS_PASSWORD=your_password
```

### 3. Run the pipeline

**Full pipeline for Agatti Island (2016–2024):**
```bash
reefscan --site agatti --start-year 2016 --end-year 2024
```

**With XGBoost and GLCM texture features:**
```bash
reefscan --site havelock --model xgb --texture
```

**Skip downloading (use local .SAFE files already in data/raw/):**
```bash
reefscan --site agatti --skip-download
```

---

## Module Usage (Python API)

```python
from reefscan.main import run_pipeline

# Run full pipeline programmatically
run_pipeline(
    site_name="agatti",
    start_year=2016,
    end_year=2024,
    model_type="rf",
    include_texture=False,
    skip_download=False,
)
```

### Individual modules

```python
from pathlib import Path
from reefscan.preprocess import build_band_stack, apply_water_mask
from reefscan.indices import compute_all_indices
from reefscan.visualize import plot_index_map

# Build a band stack from a .SAFE folder
stack_path = build_band_stack(
    safe_dir=Path("data/raw/S2A_MSIL2A_20160315.SAFE"),
    site_name="agatti",
)

# Compute water mask and indices
water_mask = apply_water_mask(stack_path)
indices = compute_all_indices(stack_path, water_mask=water_mask)

# Visualize NDCI
fig = plot_index_map(
    indices["NDCI"],
    index_name="NDCI",
    site_name="agatti",
    date_str="2016-03-15",
    save_path=Path("outputs/figures/agatti_2016_NDCI.png"),
)
```

---

## Classification Classes

| Code | Class | Colour | Description |
|------|-------|--------|-------------|
| 0 | Healthy Coral | 🟢 `#00CC66` | Live coral with zooxanthellae |
| 1 | Bleached Coral | ⬜ `#FFFFFF` | Coral expelling zooxanthellae (heat stress) |
| 2 | Dead Coral | 🟤 `#8B4513` | Bare coral skeleton |
| 3 | Sand | 🟡 `#F5DEB3` | Carbonate sand substrate |
| 4 | Algae | 🍀 `#006400` | Algal overgrowth on dead reef |
| 5 | Seagrass | 🌿 `#228B22` | Seagrass beds |
| 6 | Deep Water | 🔵 `#00008B` | Open/deep water column |

---

## Spectral Indices

| Index | Formula | Reef Health Signal |
|-------|---------|-------------------|
| NDWI | (B03 – B08) / (B03 + B08) | Low = turbid/stressed |
| NDCI | (B05 – B04) / (B05 + B04) | High = algal overgrowth (mortality) |
| TI | B03 / B08 | High = sediment stress |
| SWIR Ratio | B11 / B12 | Reef vs. land sediment |
| NDVI | (B08 – B04) / (B08 + B04) | High = seagrass/algae |
| DII | ln(Bi) – (Ki/Kj)·ln(Bj) | Depth-corrected substrate |

---

## Adding Training Labels

Place a GeoJSON or Shapefile in `data/labels/` named `<site_name>_labels.geojson`.  
The file must contain a column named `class` with values matching the class names above:
- `healthy_coral`, `bleached_coral`, `dead_coral`, `sand`, `algae`, `seagrass`, `deep_water`

The pipeline will automatically detect the label file and run training.

---

## Priority Sites

| Priority | Island | Region | Reef Area |
|----------|--------|--------|-----------|
| 1 | Agatti | Lakshadweep | ~17 km² |
| 2 | Bangaram | Lakshadweep | ~10 km² |
| 3 | Kavaratti | Lakshadweep | ~8 km² |
| 4 | Havelock (Swaraj Dweep) | Andaman | ~25 km² |
| 5 | Neil Island | Andaman | ~8 km² |
| 6 | North Button | Andaman | ~5 km² |

---

## Key Timeline Events (2016–2024)

| Year | Event | Reef Impact |
|------|-------|-------------|
| 2015–2016 | Global Mass Bleaching Event #3 | 50–80% coral mortality in Lakshadweep |
| 2017–2018 | Recovery Period | Algal colonisation of dead skeletons |
| 2019 | Pre-El Niño Buildup | Minor bleaching, early stress detection |
| 2020 | COVID-19 / Reduced Tourism | Possible reduced local stressors |
| 2021–2022 | La Niña Cooling | Favourable recovery conditions |
| 2023 | Building El Niño | Rising SSTs, stress precursors |
| 2024 | Ongoing Warming | Continued monitoring critical |

---

## SegFormer Deep Learning Subsystem

ReefScan India includes a 10-channel SegFormer Vision Transformer for dense pixel-wise habitat mapping and multi-temporal change detection:

```powershell
# 1. Prepare Weak Training Masks (2016 & 2024)
python -m reefscan.segformer.pipeline prep-weak-labels --site agatti

# 2. Train SegFormer Model (50 Epochs)
python -m reefscan.segformer.pipeline train --site agatti --epochs 50

# 3. Predict Habitat Map
python -m reefscan.segformer.pipeline predict --site agatti --stack "data\processed\agatti_20160306_stack.tif"
python -m reefscan.segformer.pipeline predict --site agatti --stack "data\processed\agatti_20241030_stack.tif"

# 4. Multi-Temporal Change Detection
python -m reefscan.segformer.pipeline changedet --site agatti `
    --map1 "data\segformer\habitat_maps\agatti_20160306_habitat_map.tif" `
    --map2 "data\segformer\habitat_maps\agatti_20241030_habitat_map.tif" `
    --year1 2016 --year2 2024
```

### Verified Real Model Performance (50-Epoch Real Sentinel-2 Run)
- **Validation Pixel Accuracy**: **82.02%**
- **Validation mIoU**: **0.4677**
- **Healthy Coral F1**: **90.57%**
- **Bleached Coral F1**: **61.73%**
- **Algae F1**: **69.15%**
- **Sand F1**: **69.79%**

---

## License

MIT License. Data is subject to Copernicus open data terms.

