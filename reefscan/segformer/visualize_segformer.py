"""
ReefScan India - SegFormer Visualization Module
Renders the habitat map (5-class) and change detection map (transition
classes) as colored PNGs matching the project spec's color scheme.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from reefscan.segformer import config_seg as sconfig
from reefscan.segformer.change_detection import CHANGE_ID_TO_LABEL, NODATA_CHANGE_ID

logger = logging.getLogger(__name__)


def plot_habitat_map(
    habitat_map: np.ndarray,
    title: str = "Habitat Map",
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (10, 8),
) -> plt.Figure:
    """Render a 5-class habitat map with the project spec's color scheme."""
    colors = [sconfig.SEG_CLASS_COLORS[sconfig.SEG_CLASSES[i]] for i in range(sconfig.NUM_SEG_CLASSES)]
    cmap = mcolors.ListedColormap(colors)
    bounds = list(range(sconfig.NUM_SEG_CLASSES + 1))
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    display = np.ma.masked_where(habitat_map == 255, habitat_map)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(display, cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")

    patches = [
        mpatches.Patch(color=sconfig.SEG_CLASS_COLORS[name], label=name.replace("_", " ").title())
        for name in sconfig.SEG_CLASS_NAMES
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=9, framealpha=0.9)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved habitat map figure to %s", save_path)
    plt.close(fig)
    return fig



def plot_change_map(
    change_map: np.ndarray,
    title: str = "Change Detection Map",
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (10, 8),
) -> plt.Figure:
    """Render the pixel-wise change map with the project spec's color scheme."""
    labels_in_order = list(CHANGE_ID_TO_LABEL.values())
    colors = [sconfig.CHANGE_COLORS.get(label, "#999999") for label in labels_in_order]
    cmap = mcolors.ListedColormap(colors)
    bounds = list(range(len(labels_in_order) + 1))
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    display = np.ma.masked_where(change_map == NODATA_CHANGE_ID, change_map)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(display, cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")

    patches = [
        mpatches.Patch(color=sconfig.CHANGE_COLORS.get(label, "#999999"), label=label)
        for label in labels_in_order
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=9, framealpha=0.9)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved change map figure to %s", save_path)
    return fig


def plot_change_breakdown(
    stats: dict,
    title: str = "Coral Reef Change Statistics",
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (8, 5),
) -> plt.Figure:
    """Render a bar chart summarizing the percentage area change across categories."""
    categories = [k for k in stats.keys() if k != "total_valid_pixels" and k != "error"]
    percentages = [stats[k] for k in categories]
    colors = [sconfig.CHANGE_COLORS.get(cat, "#999999") for cat in categories]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(categories, percentages, color=colors, edgecolor="black", linewidth=0.8)

    ax.set_ylabel("Area (%)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(percentages + [10]) * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bar, pct in zip(bars, percentages):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 1.0, f"{pct:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved change breakdown figure to %s", save_path)
    return fig

