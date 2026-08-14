"""
ReefScan India - SegFormer Pipeline CLI
Single entry point for the whole SegFormer + change-detection workflow.

Usage
-----
  # 1. Generate labels (pick ONE):
  python -m reefscan.segformer.pipeline prep-weak-labels --site agatti
  python -m reefscan.segformer.pipeline prep-real-labels --site agatti \
      --geojson data/labels_manual/agatti_segformer_labels.geojson

  # 2. Train
  python -m reefscan.segformer.pipeline train --site agatti --epochs 50

  # 3. Predict habitat maps for two dates
  python -m reefscan.segformer.pipeline predict --site agatti \
      --stack data/processed/agatti_2018XXXX_stack.tif
  python -m reefscan.segformer.pipeline predict --site agatti \
      --stack data/processed/agatti_2025XXXX_stack.tif

  # 4. Change detection between the two resulting habitat maps
  python -m reefscan.segformer.pipeline changedet --site agatti \
      --map1 data/segformer/habitat_maps/agatti_2018XXXX_habitat_map.tif \
      --map2 data/segformer/habitat_maps/agatti_2025XXXX_habitat_map.tif \
      --year1 2018 --year2 2025
"""

import argparse
import logging
from pathlib import Path

import rasterio

from reefscan import config
from reefscan.indices import compute_all_indices
from reefscan.segformer import config_seg as sconfig
from reefscan.segformer.change_detection import (
    detect_change, save_change_outputs, compute_change_statistics,
)
from reefscan.segformer.dataset import build_input_tensor
from reefscan.segformer.labels import generate_weak_labels, rasterize_polygon_labels
from reefscan.segformer.predict import predict_habitat_map
from reefscan.segformer.train import train_segformer
from reefscan.segformer.evaluate import (
    evaluate_change_detection, evaluate_segmentation, evaluate_rf_vs_segformer,
)
from reefscan.segformer.visualize_segformer import (
    plot_habitat_map, plot_change_map, plot_change_breakdown,
)

logger = logging.getLogger(__name__)



def cmd_prep_weak_labels(args):
    stacks = sorted(config.PROCESSED_DIR.glob(f"{args.site}_*stack*.tif"))
    if not stacks:
        raise FileNotFoundError(
            f"No processed stacks found for site '{args.site}' in {config.PROCESSED_DIR}. "
            f"Run the main RF pipeline first (`reefscan --site {args.site} ...`) so "
            f"preprocessed stacks exist."
        )
    for stack_path in stacks:
        with rasterio.open(stack_path) as src:
            bands = {}
            for name in ["B02", "B03", "B04"]:
                idx = config.BAND_INDEX[name] + 1
                bands[name] = src.read(idx).astype("float32")
        indices = compute_all_indices(stack_path)
        mask = generate_weak_labels(bands, indices)
        out_path = sconfig.SEG_MASKS_DIR / f"{stack_path.stem}_mask.npy"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        import numpy as np
        np.save(out_path, mask)
        logger.info("Weak label mask saved: %s", out_path)


def cmd_prep_real_labels(args):
    stacks = sorted(config.PROCESSED_DIR.glob(f"{args.site}_*stack*.tif"))
    if not stacks:
        raise FileNotFoundError(f"No processed stacks found for site '{args.site}'.")
    reference = stacks[0]
    out_path = sconfig.SEG_MASKS_DIR / f"{reference.stem}_mask.tif"
    rasterize_polygon_labels(Path(args.geojson), reference, out_path=out_path)


def cmd_train(args):
    train_segformer(args.site, epochs=args.epochs, batch_size=args.batch_size)


def cmd_predict(args):
    ckpt = args.checkpoint or (sconfig.SEG_CHECKPOINTS_DIR / f"segformer_{args.site}_best.pt")
    habitat_map = predict_habitat_map(Path(args.stack), Path(ckpt))
    png_path = sconfig.SEG_HABITAT_MAPS_DIR / f"{Path(args.stack).stem}_habitat_map.png"
    try:
        plot_habitat_map(habitat_map, title=f"{args.site} Habitat Map", save_path=png_path)
    except Exception as e:
        logger.warning("Could not render habitat map figure: %s", e)

    print(f"\nPrediction complete!")
    print(f"  GeoTIFF Map: {sconfig.SEG_HABITAT_MAPS_DIR / (Path(args.stack).stem.replace('_stack', '') + '_habitat_map.tif')}")
    print(f"  PNG Figure:  {png_path}")



def cmd_changedet(args):
    with rasterio.open(args.map1) as s1:
        m1 = s1.read(1)
    with rasterio.open(args.map2) as s2:
        m2 = s2.read(1)

    change_map = detect_change(m1, m2)
    save_change_outputs(change_map, Path(args.map1), args.year1, args.year2, args.site)

    png_path = sconfig.SEG_CHANGE_MAPS_DIR / f"{args.site}_change_{args.year1}_{args.year2}.png"
    plot_change_map(change_map, title=f"{args.site} Change: {args.year1}-{args.year2}", save_path=png_path)

    stats = compute_change_statistics(change_map)
    bar_path = sconfig.SEG_CHANGE_MAPS_DIR / f"{args.site}_change_stats_{args.year1}_{args.year2}.png"
    plot_change_breakdown(stats, title=f"{args.site} Change Area Breakdown ({args.year1}-{args.year2})", save_path=bar_path)

    print("\n=== Change Detection Summary ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")


def cmd_evaluate(args):
    with rasterio.open(args.pred) as p_file:
        pred = p_file.read(1)
    with rasterio.open(args.gt) as g_file:
        gt = g_file.read(1)

    if args.type == "segmentation":
        res = evaluate_segmentation(pred, gt, sconfig.NUM_SEG_CLASSES)
    else:
        res = evaluate_change_detection(pred, gt)

    import json
    print("\n=== Evaluation Results ===")
    print(json.dumps(res, indent=2))


def cmd_compare_rf(args):
    rf_path = Path(args.rf_map)
    seg_path = Path(args.seg_map)

    if not rf_path.exists():
        logger.error("Random Forest prediction map not found at %s. Please run RF inference script first.", rf_path)
        print(f"\n[Error] Random Forest map not found: {rf_path}\nRun RF prediction script to generate {rf_path} before comparing.")
        return

    if not seg_path.exists():
        logger.error("SegFormer prediction map not found at %s.", seg_path)
        print(f"\n[Error] SegFormer map not found: {seg_path}\nRun SegFormer prediction first.")
        return

    with rasterio.open(rf_path) as f_rf:
        rf_map = f_rf.read(1)
    with rasterio.open(seg_path) as f_seg:
        seg_map = f_seg.read(1)

    gt_mask = None
    if args.gt:
        with rasterio.open(args.gt) as f_gt:
            gt_mask = f_gt.read(1)

    comparison = evaluate_rf_vs_segformer(rf_map, seg_map, ground_truth_mask=gt_mask)
    import json
    print("\n=== Random Forest vs SegFormer Comparison ===")
    print(json.dumps(comparison, indent=2))



def main():
    parser = argparse.ArgumentParser(description="ReefScan SegFormer change-detection pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("prep-weak-labels", help="Generate heuristic labels for smoke-testing (NOT for reported results)")
    p1.add_argument("--site", required=True)
    p1.set_defaults(func=cmd_prep_weak_labels)

    p2 = sub.add_parser("prep-real-labels", help="Rasterize manually-drawn polygon labels")
    p2.add_argument("--site", required=True)
    p2.add_argument("--geojson", required=True)
    p2.set_defaults(func=cmd_prep_real_labels)

    p3 = sub.add_parser("train", help="Train SegFormer")
    p3.add_argument("--site", required=True)
    p3.add_argument("--epochs", type=int, default=sconfig.NUM_EPOCHS)
    p3.add_argument("--batch-size", type=int, default=sconfig.BATCH_SIZE)
    p3.set_defaults(func=cmd_train)

    p4 = sub.add_parser("predict", help="Predict a habitat map for one scene")
    p4.add_argument("--site", required=True)
    p4.add_argument("--stack", required=True)
    p4.add_argument("--checkpoint", default=None)
    p4.set_defaults(func=cmd_predict)

    p5 = sub.add_parser("changedet", help="Compare two habitat maps")
    p5.add_argument("--site", required=True)
    p5.add_argument("--map1", required=True)
    p5.add_argument("--map2", required=True)
    p5.add_argument("--year1", type=int, required=True)
    p5.add_argument("--year2", type=int, required=True)
    p5.set_defaults(func=cmd_changedet)

    p6 = sub.add_parser("evaluate", help="Evaluate segmentation or change detection map against ground truth")
    p6.add_argument("--pred", required=True, help="Predicted raster path")
    p6.add_argument("--gt", required=True, help="Ground truth raster path")
    p6.add_argument("--type", choices=["segmentation", "change"], default="segmentation")
    p6.set_defaults(func=cmd_evaluate)

    p7 = sub.add_parser("compare-rf", help="Compare Random Forest predictions vs SegFormer predictions")
    p7.add_argument("--rf-map", required=True, help="Random Forest prediction map (7-class)")
    p7.add_argument("--seg-map", required=True, help="SegFormer prediction map (5-class)")
    p7.add_argument("--gt", default=None, help="Optional ground truth mask")
    p7.set_defaults(func=cmd_compare_rf)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args.func(args)

if __name__ == "__main__":
    main()
