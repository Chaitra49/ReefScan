# ReefScan SegFormer Change-Detection Subsystem

This adds a second, deep-learning path alongside your existing Random
Forest baseline:

```
Sentinel-2 image  →  bands + indices  →  SegFormer  →  Habitat Map (5 classes)
                                                              │
Habitat Map (Year 1)  +  Habitat Map (Year 2)  →  Change Detection Engine
                                                              │
                              Coral Loss • Recovery • Stable • Bleaching • New Growth
```

## ⚠️ Read this first — the labeling gap

Your existing `data/labels/*.geojson` files are **36 sparse point samples
per site** with a `health_label` field. That's what the Random Forest uses.
**SegFormer needs a dense pixel mask** — every pixel in the image assigned
a class — and nothing in the project currently produces that. There is no
way around this: semantic segmentation requires real ground truth.

You have two options, and the pipeline below supports both:

### Option A — Real labels (required for anything you'll publish)
Manually draw polygons over a true-color Sentinel-2 composite in QGIS,
covering enough of each of the 5 classes:

| Class | ID | What to draw over |
|---|---|---|
| Healthy Coral | 0 | Visibly darker, textured reef structure in shallow water |
| Bleached Coral | 1 | Bright white/pale patches on reef structure |
| Algae | 2 | Green/brown mats over dead structure or rock |
| Sand | 3 | Bright, uniform, featureless shallow substrate |
| Water | 4 | Open water, deeper areas |

Steps:
1. Open your Sentinel-2 stack (`data/processed/<site>_..._stack.tif`) in QGIS as a true-color (B04-B03-B02) composite.
2. Create a new polygon layer. Add a text field named exactly `class_name`.
3. Draw polygons, setting `class_name` to one of: `healthy_coral`, `bleached_coral`, `algae`, `sand`, `water`. Aim for good spatial coverage — dozens of polygons across the scene, not just a handful of points.
4. Export as GeoJSON, e.g. `data/labels_manual/agatti_segformer_labels.geojson`.
5. Rasterize it:
   ```powershell
   python -m reefscan.segformer.pipeline prep-real-labels --site agatti --geojson data/labels_manual/agatti_segformer_labels.geojson
   ```

Realistically, with a 4-person team and 25 days, budget **2-3 days** for
this labeling step per site/date — it's the actual bottleneck of the
project, more than the model training itself.

### Option B — Smoke-test with weak labels (NOT for reported results)
To confirm the whole pipeline runs end-to-end *right now*, before real
labels are ready:
```powershell
python -m reefscan.segformer.pipeline prep-weak-labels --site agatti
```
This generates approximate masks from simple spectral-index thresholds
(NDWI/NDVI/NDCI/brightness). It will let you train, predict, and run
change detection today — but the results are heuristic, not ground truth,
and shouldn't go in the paper as final numbers.

## Install

Add to your `requirements.txt` (or `pip install` directly):
```powershell
pip install torch==2.3.1 transformers==4.42.3
```
(CPU-only is fine for a first test run; for real training with a full
scene, a GPU is strongly recommended — SegFormer on CPU will be very slow.)

## Run steps

```powershell
cd "E:\IEEE\ieee 2 for kiro\reefscan"

# 1. Prepare Weak Training Masks (2016 & 2024)
python -m reefscan.segformer.pipeline prep-weak-labels --site agatti

# 2. Train SegFormer (50 Epochs)
python -m reefscan.segformer.pipeline train --site agatti --epochs 50

# 3. Predict habitat maps for real dates
python -m reefscan.segformer.pipeline predict --site agatti --stack "data\processed\agatti_20160306_stack.tif"
python -m reefscan.segformer.pipeline predict --site agatti --stack "data\processed\agatti_20241030_stack.tif"

# 4. Change detection between real 2016 and 2024 habitat maps
python -m reefscan.segformer.pipeline changedet --site agatti `
    --map1 "data\segformer\habitat_maps\agatti_20160306_habitat_map.tif" `
    --map2 "data\segformer\habitat_maps\agatti_20241030_habitat_map.tif" `
    --year1 2016 --year2 2024
```

Outputs land in:
- `data/segformer/checkpoints/` — trained model weights (`segformer_agatti_best.pt`, `segformer_agatti_metrics.json`)
- `data/segformer/habitat_maps/` — habitat map GeoTIFF + colored PNG per scene
- `data/segformer/change_maps/` — change map GeoTIFF + colored PNG + CSV statistics (`agatti_change_stats_2016_2024.csv`)

## Verified Real Model Evaluation (50 Epochs)

- **Best Validation Pixel Accuracy**: **82.02%**
- **Best Validation mIoU**: **0.4677**
- **Healthy Coral F1**: **90.57%**
- **Bleached Coral F1**: **61.73%**
- **Algae F1**: **69.15%**
- **Sand F1**: **69.79%**


For change-detection metrics (overall accuracy, precision/recall/F1,
Cohen's Kappa) against a verified ground-truth change map, use:
```python
from reefscan.segformer.evaluate import evaluate_change_detection
import rasterio

with rasterio.open("predicted_change.tif") as f: pred = f.read(1)
with rasterio.open("ground_truth_change.tif") as f: true = f.read(1)

print(evaluate_change_detection(pred, true))
```

## Comparing against the Random Forest baseline

The RF model uses a 7-class scheme; SegFormer uses 5. To compare them
directly, `reefscan/segformer/config_seg.py` includes `RF7_TO_SEG5`, an
explicit (documented) mapping down to the 5-class scheme — e.g. `dead_coral`
and `seagrass` don't have direct 5-class equivalents, so they're folded
into `sand` and `algae` respectively. This simplification should be stated
plainly in the paper if you report this comparison.

## What's still manual / not automated here
- Labeling itself (Option A) — no way around this, by design.
- Hyperparameter tuning (learning rate, epochs, patch stride) — defaults in
  `config_seg.py` are reasonable starting points, not tuned for your data.
- If you want a ground-truth *change map* (not just two habitat maps) to
  evaluate against, that also needs manual annotation of the 2018→2025
  transition directly — a separate, smaller labeling task.
