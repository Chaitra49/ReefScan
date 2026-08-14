"""
ReefScan India - SegFormer Training Module
Trains SegFormer on labeled (image, mask) patches and reports segmentation
metrics: mean IoU (primary), pixel accuracy, precision, recall, F1 per class.

Usage
-----
    python -m reefscan.segformer.train --site agatti --epochs 50
"""

import argparse
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, random_split

from reefscan import config
from reefscan.segformer import config_seg as sconfig
from reefscan.segformer.dataset import HabitatPatchDataset
from reefscan.segformer.model import build_model, save_checkpoint

logger = logging.getLogger(__name__)

IGNORE_INDEX = 255


def compute_confusion_matrix(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> np.ndarray:
    """Build a (num_classes, num_classes) confusion matrix, ignoring IGNORE_INDEX."""
    valid = targets != IGNORE_INDEX
    p, t = preds[valid], targets[valid]
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    idx = t * num_classes + p
    counts = np.bincount(idx, minlength=num_classes * num_classes)
    cm += counts.reshape(num_classes, num_classes)
    return cm


def metrics_from_confusion(cm: np.ndarray) -> dict:
    """Derive mIoU, pixel accuracy, and per-class precision/recall/F1 from a confusion matrix."""
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp

    iou = tp / np.maximum(tp + fp + fn, 1e-9)
    pixel_acc = tp.sum() / np.maximum(cm.sum(), 1e-9)

    precision = tp / np.maximum(tp + fp, 1e-9)
    recall = tp / np.maximum(tp + fn, 1e-9)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)

    return {
        "mean_iou": float(np.nanmean(iou)),
        "per_class_iou": {sconfig.SEG_CLASSES[i]: float(iou[i]) for i in range(len(iou))},
        "pixel_accuracy": float(pixel_acc),
        "per_class_precision": {sconfig.SEG_CLASSES[i]: float(precision[i]) for i in range(len(precision))},
        "per_class_recall": {sconfig.SEG_CLASSES[i]: float(recall[i]) for i in range(len(recall))},
        "per_class_f1": {sconfig.SEG_CLASSES[i]: float(f1[i]) for i in range(len(f1))},
    }


def run_epoch(model, loader, optimizer, device, num_classes, train: bool) -> Tuple[float, dict]:
    model.train() if train else model.eval()
    total_loss, n_batches = 0.0, 0
    cm_total = np.zeros((num_classes, num_classes), dtype=np.int64)

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)

            outputs = model(pixel_values=images)
            logits = outputs.logits  # (B, num_classes, h/4, w/4)
            logits_up = F.interpolate(
                logits, size=masks.shape[-2:], mode="bilinear", align_corners=False,
            )

            loss = F.cross_entropy(logits_up, masks, ignore_index=IGNORE_INDEX)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1

            preds = logits_up.argmax(dim=1).cpu().numpy()
            cm_total += compute_confusion_matrix(
                preds.reshape(-1), masks.cpu().numpy().reshape(-1), num_classes,
            )

    avg_loss = total_loss / max(n_batches, 1)
    return avg_loss, metrics_from_confusion(cm_total)


def find_stack_mask_pairs(site_name: str) -> List[Tuple[Path, Path]]:
    """
    Locate (band-stack, mask) pairs for a site. Expects masks to already
    exist under sconfig.SEG_MASKS_DIR, named '<stack_stem>.tif' or '.npy'
    matching a stack in config.PROCESSED_DIR / config.FEATURES_DIR.
    Run labels.rasterize_polygon_labels() (or generate_weak_labels() for a
    smoke test) first to produce these masks.
    """
    stacks = sorted(config.PROCESSED_DIR.glob(f"{site_name}_*stack*.tif"))
    pairs = []
    for stack in stacks:
        for ext in (".tif", ".npy"):
            candidate = sconfig.SEG_MASKS_DIR / f"{stack.stem}_mask{ext}"
            if candidate.exists():
                pairs.append((stack, candidate))
                break
    if not pairs:
        raise FileNotFoundError(
            f"No mask files found in {sconfig.SEG_MASKS_DIR} matching stacks "
            f"for site '{site_name}'. Generate masks first -- see "
            f"reefscan/segformer/labels.py and README_SEGFORMER.md."
        )
    return pairs


def train_segformer(
    site_name: str,
    epochs: int = sconfig.NUM_EPOCHS,
    batch_size: int = sconfig.BATCH_SIZE,
    lr: float = sconfig.LEARNING_RATE,
    augment: bool = True,
    device: str = None,
) -> Path:
    import json

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on device: %s (augment=%s)", device, augment)

    pairs = find_stack_mask_pairs(site_name)
    raw_dataset = HabitatPatchDataset(pairs, augment=False)

    val_len = max(int(len(raw_dataset) * sconfig.VAL_SPLIT), 1)
    train_len = max(len(raw_dataset) - val_len, 1)
    generator = torch.Generator().manual_seed(sconfig.RANDOM_SEED)

    indices = list(range(len(raw_dataset)))
    train_indices, val_indices = random_split(indices, [train_len, val_len], generator=generator)

    train_ds = torch.utils.data.Subset(
        HabitatPatchDataset(pairs, augment=augment), train_indices.indices
    )
    val_ds = torch.utils.data.Subset(
        HabitatPatchDataset(pairs, augment=False), val_indices.indices
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    best_miou = -1.0
    ckpt_path = sconfig.SEG_CHECKPOINTS_DIR / f"segformer_{site_name}_best.pt"
    metrics_path = sconfig.SEG_CHECKPOINTS_DIR / f"segformer_{site_name}_metrics.json"

    history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_metrics = run_epoch(model, train_loader, optimizer, device, sconfig.NUM_SEG_CLASSES, train=True)
        val_loss, val_metrics = run_epoch(model, val_loader, optimizer, device, sconfig.NUM_SEG_CLASSES, train=False)

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_mIoU": train_metrics["mean_iou"],
            "val_mIoU": val_metrics["mean_iou"],
            "val_pixel_accuracy": val_metrics["pixel_accuracy"],
            "val_per_class_f1": val_metrics["per_class_f1"],
        }
        history.append(epoch_record)

        logger.info(
            "Epoch %d/%d | train_loss=%.4f val_loss=%.4f | "
            "train_mIoU=%.4f val_mIoU=%.4f val_pixel_acc=%.4f",
            epoch, epochs, train_loss, val_loss,
            train_metrics["mean_iou"], val_metrics["mean_iou"], val_metrics["pixel_accuracy"],
        )

        if val_metrics["mean_iou"] > best_miou:
            best_miou = val_metrics["mean_iou"]
            save_checkpoint(model, ckpt_path)
            logger.info("New best val mIoU: %.4f -- checkpoint saved to %s", best_miou, ckpt_path)

    with open(metrics_path, "w") as f:
        json.dump({"best_val_mIoU": best_miou, "history": history}, f, indent=2)
    logger.info("Training complete. Best val mIoU: %.4f. Saved metrics to %s", best_miou, metrics_path)

    return ckpt_path


def main():
    parser = argparse.ArgumentParser(description="Train SegFormer for coral habitat segmentation.")
    parser.add_argument("--site", required=True, help="Site name from config.SITES")
    parser.add_argument("--epochs", type=int, default=sconfig.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=sconfig.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=sconfig.LEARNING_RATE)
    parser.add_argument("--no-augment", action="store_true", help="Disable data augmentation")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    train_segformer(
        args.site,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        augment=not args.no_augment,
    )


if __name__ == "__main__":
    main()

