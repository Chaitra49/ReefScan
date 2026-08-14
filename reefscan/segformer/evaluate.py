"""
ReefScan India - Evaluation Module
Segmentation metrics: mean IoU, pixel accuracy, precision/recall/F1 (reuses
reefscan.segformer.train.metrics_from_confusion).
Change-detection metrics: overall accuracy, precision/recall/F1, Cohen's Kappa.
"""

import logging
from typing import Dict

import numpy as np
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

from reefscan.segformer.change_detection import CHANGE_ID_TO_LABEL, NODATA_CHANGE_ID
from reefscan.segformer.train import compute_confusion_matrix, metrics_from_confusion

logger = logging.getLogger(__name__)


def evaluate_segmentation(pred_mask: np.ndarray, true_mask: np.ndarray, num_classes: int) -> Dict:
    """Segmentation evaluation: mIoU, pixel accuracy, per-class P/R/F1."""
    cm = compute_confusion_matrix(pred_mask.reshape(-1), true_mask.reshape(-1), num_classes)
    return metrics_from_confusion(cm)


def evaluate_change_detection(pred_change_map: np.ndarray, true_change_map: np.ndarray) -> Dict:
    """
    Change-detection evaluation against a ground-truth change map (e.g. from
    manually verified before/after habitat maps).

    Returns overall accuracy, macro precision/recall/F1, per-class metrics,
    and Cohen's Kappa (standard for change-detection studies since it
    corrects for chance agreement, unlike raw accuracy).
    """
    valid = (pred_change_map != NODATA_CHANGE_ID) & (true_change_map != NODATA_CHANGE_ID)
    p = pred_change_map[valid].reshape(-1)
    t = true_change_map[valid].reshape(-1)

    if p.size == 0:
        return {"error": "No valid overlapping pixels between prediction and ground truth."}

    overall_accuracy = float((p == t).mean())
    kappa = float(cohen_kappa_score(t, p))

    labels_present = sorted(set(t.tolist()) | set(p.tolist()))
    precision, recall, f1, support = precision_recall_fscore_support(
        t, p, labels=labels_present, average=None, zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        t, p, labels=labels_present, average="macro", zero_division=0,
    )

    per_class = {
        CHANGE_ID_TO_LABEL.get(lbl, f"class_{lbl}"): {
            "precision": float(pr), "recall": float(rc), "f1": float(f1s), "support": int(sup),
        }
        for lbl, pr, rc, f1s, sup in zip(labels_present, precision, recall, f1, support)
    }

    return {
        "overall_accuracy": overall_accuracy,
        "cohen_kappa": kappa,
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
    }


def map_rf7_to_seg5_mask(rf_mask: np.ndarray) -> np.ndarray:
    """
    Convert a 7-class RF map (0: healthy_coral, 1: bleached_coral, 2: dead_coral,
    3: sand, 4: algae, 5: seagrass, 6: deep_water) to the 5-class SegFormer map
    (0: healthy_coral, 1: bleached_coral, 2: algae, 3: sand, 4: water).
    """
    from reefscan import config
    from reefscan.segformer import config_seg as sconfig

    seg5_name_to_id = {v: k for k, v in sconfig.SEG_CLASSES.items()}
    mapped = np.full(rf_mask.shape, 255, dtype=np.uint8)

    for rf_code, rf_name in config.CLASSES.items():
        if rf_name in sconfig.RF7_TO_SEG5:
            seg5_name = sconfig.RF7_TO_SEG5[rf_name]
            seg5_id = seg5_name_to_id[seg5_name]
            mapped[rf_mask == rf_code] = seg5_id

    return mapped


def evaluate_rf_vs_segformer(
    rf_pred_mask: np.ndarray,
    segformer_pred_mask: np.ndarray,
    ground_truth_mask: np.ndarray = None,
) -> Dict:
    """
    Comparative evaluation between Random Forest baseline and SegFormer.
    Maps RF predictions from 7-class to 5-class before evaluation.
    """
    from reefscan.segformer import config_seg as sconfig

    rf_mapped = map_rf7_to_seg5_mask(rf_pred_mask)

    if ground_truth_mask is not None:
        rf_metrics = evaluate_segmentation(rf_mapped, ground_truth_mask, sconfig.NUM_SEG_CLASSES)
        seg_metrics = evaluate_segmentation(segformer_pred_mask, ground_truth_mask, sconfig.NUM_SEG_CLASSES)
        comparison = {
            "rf_baseline": rf_metrics,
            "segformer": seg_metrics,
            "miou_delta": seg_metrics["mean_iou"] - rf_metrics["mean_iou"],
            "accuracy_delta": seg_metrics["pixel_accuracy"] - rf_metrics["pixel_accuracy"],
        }
    else:
        # Cross-model agreement matrix & Kappa
        valid = (rf_mapped != 255) & (segformer_pred_mask != 255)
        p1 = rf_mapped[valid]
        p2 = segformer_pred_mask[valid]
        agreement = float((p1 == p2).mean()) if p1.size > 0 else 0.0
        kappa = float(cohen_kappa_score(p1, p2)) if p1.size > 0 else 0.0
        comparison = {
            "cross_model_agreement": agreement,
            "cohen_kappa_agreement": kappa,
        }

    return comparison

