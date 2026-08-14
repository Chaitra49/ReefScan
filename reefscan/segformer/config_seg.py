"""
ReefScan India - SegFormer Sub-package Configuration
Defines the 5-class habitat scheme used for change detection, separate from
the 7-class scheme used by the existing Random Forest baseline (kept intact
for the Phase-1 RF-vs-SegFormer comparison the project spec asks for).
"""

from pathlib import Path

# ─── 5-class habitat scheme (per project spec) ───────────────────────────────
SEG_CLASSES = {
    0: "healthy_coral",
    1: "bleached_coral",
    2: "algae",
    3: "sand",
    4: "water",
}
NUM_SEG_CLASSES = len(SEG_CLASSES)
SEG_CLASS_NAMES = list(SEG_CLASSES.values())

SEG_CLASS_COLORS = {
    "healthy_coral":  "#1a9850",  # green
    "bleached_coral": "#fee08b",  # yellow
    "algae":          "#005a32",  # dark green
    "sand":           "#a6611a",  # brown
    "water":          "#2166ac",  # blue
}

# Mapping from the existing 7-class RF scheme down to the 5-class SegFormer
# scheme, purely so the two model outputs can be compared apples-to-apples.
# This is a simplification -- documented explicitly, not hidden:
#   dead_coral -> sand      (bare/algae-covered dead structure reads spectrally
#                            closest to sand/rubble in this scheme)
#   seagrass   -> algae     (both vegetated-but-not-coral)
#   deep_water -> water
RF7_TO_SEG5 = {
    "healthy_coral":  "healthy_coral",
    "bleached_coral": "bleached_coral",
    "dead_coral":     "sand",
    "sand":           "sand",
    "algae":          "algae",
    "seagrass":       "algae",
    "deep_water":     "water",
}

# ─── Change-detection transition classes ─────────────────────────────────────
# (from_class, to_class) -> change_label
CHANGE_RULES = {
    ("healthy_coral", "healthy_coral"): "Stable",
    ("bleached_coral", "bleached_coral"): "Stable",
    ("algae", "algae"): "Stable",
    ("sand", "sand"): "Stable",
    ("water", "water"): "Stable",
    ("healthy_coral", "bleached_coral"): "Bleaching",
    ("healthy_coral", "sand"): "Coral Loss",
    ("healthy_coral", "algae"): "Coral Loss",
    ("bleached_coral", "sand"): "Coral Loss",
    ("bleached_coral", "healthy_coral"): "Recovery",
    ("algae", "healthy_coral"): "Recovery",
    ("sand", "healthy_coral"): "Recovery",
    ("water", "healthy_coral"): "New Growth",
    ("water", "bleached_coral"): "New Growth",
    ("water", "algae"): "New Growth",
}
DEFAULT_CHANGE_LABEL = "Other Change"

CHANGE_COLORS = {
    "Stable":      "#2166ac",  # blue
    "Recovery":    "#1a9850",  # green
    "Bleaching":   "#fdae61",  # orange
    "Coral Loss":  "#d73027",  # red
    "New Growth":  "#66c2a4",  # teal
    "Other Change":"#999999",  # grey
}

# ─── Patch / model settings ──────────────────────────────────────────────────
PATCH_SIZE = 256               # Patch resolution (256x256 or 512x512)
PATCH_STRIDE = 192              # Overlap between patches (256-192=64px overlap)
PRETRAINED_MODEL = "nvidia/segformer-b0-finetuned-ade-512-512"
BATCH_SIZE = 4
NUM_EPOCHS = 50
LEARNING_RATE = 6e-5
VAL_SPLIT = 0.2
RANDOM_SEED = 42

# ─── Directories ──────────────────────────────────────────────────────────────
SEG_DIR = Path(__file__).parent.parent.parent / "data" / "segformer"
SEG_MASKS_DIR = SEG_DIR / "masks"          # rasterized ground-truth masks
SEG_PATCHES_DIR = SEG_DIR / "patches"      # cached (image_patch, mask_patch) pairs
SEG_CHECKPOINTS_DIR = SEG_DIR / "checkpoints"
SEG_HABITAT_MAPS_DIR = SEG_DIR / "habitat_maps"
SEG_CHANGE_MAPS_DIR = SEG_DIR / "change_maps"

for _d in (SEG_MASKS_DIR, SEG_PATCHES_DIR, SEG_CHECKPOINTS_DIR,
           SEG_HABITAT_MAPS_DIR, SEG_CHANGE_MAPS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Bands + indices used as SegFormer input channels (10 total per project spec).
# Must match the order produced by dataset.build_input_tensor().
INPUT_CHANNELS = [
    "B02", "B03", "B04", "B08", "B11", "B12",   # 6 raw Sentinel-2 bands
    "NDWI", "NDCI", "NDTI", "FAI",              # 4 spectral indices
]
NUM_INPUT_CHANNELS = len(INPUT_CHANNELS)

