"""
ReefScan India - Visualization Module
Generates:
  - Per-scene reef health classification maps (color-coded PNG)
  - Time-series plots of spectral indices per site
  - Trend analysis charts (2016-2024)
  - Comparison maps (pre/post bleaching events)
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colorbar import ColorbarBase

from reefscan import config

logger = logging.getLogger(__name__)

# Suppress matplotlib debug noise
logging.getLogger("matplotlib").setLevel(logging.WARNING)


# ─── Color map setup ─────────────────────────────────────────────────────────

def _build_class_colormap():
    """Build a ListedColormap for the 7 reef health classes + -1 (masked)."""
    colors = [config.CLASS_COLORS[config.CLASSES[i]] for i in range(len(config.CLASSES))]
    cmap = mcolors.ListedColormap(colors)
    # Map class codes 0-6 to [0, 1]
    bounds = list(range(len(config.CLASSES) + 1))
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    return cmap, norm


CLASS_CMAP, CLASS_NORM = _build_class_colormap()


# ─── Classification map ───────────────────────────────────────────────────────

def plot_prediction_map(
    pred_map: np.ndarray,
    title: str = "Reef Health Classification",
    site_name: str = "",
    date_str: str = "",
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (10, 8),
) -> plt.Figure:
    """
    Render a color-coded reef health classification map.

    Parameters
    ----------
    pred_map : np.ndarray  shape (H, W)  integer class codes (-1 = masked)
    title : str
    site_name : str
    date_str : str  formatted date for subtitle (e.g. '2016-03-15')
    save_path : Path, optional
    figsize : tuple

    Returns
    -------
    matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Show masked pixels (land) as light grey
    display = pred_map.astype(np.float32)
    display[pred_map < 0] = np.nan

    im = ax.imshow(
        display,
        cmap=CLASS_CMAP,
        norm=CLASS_NORM,
        interpolation="nearest",
        aspect="equal",
    )

    # Legend patches
    patches = [
        mpatches.Patch(
            color=config.CLASS_COLORS[name],
            label=name.replace("_", " ").title(),
            linewidth=1,
            edgecolor="black",
        )
        for name in config.CLASS_COLORS
    ]
    patches.append(
        mpatches.Patch(facecolor="#DDDDDD", edgecolor="black",
                       label="Land / Masked", linewidth=1)
    )

    ax.legend(
        handles=patches,
        loc="lower right",
        fontsize=8,
        framealpha=0.9,
        title="Class",
        title_fontsize=9,
    )

    full_title = title
    if site_name:
        full_title += f"\n{site_name.replace('_', ' ').title()}"
    if date_str:
        full_title += f"  |  {date_str}"

    ax.set_title(full_title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Pixel Column (E-W)")
    ax.set_ylabel("Pixel Row (N-S)")
    ax.grid(False)

    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Classification map saved: %s", save_path)

    return fig


# ─── Spectral index map ───────────────────────────────────────────────────────

def plot_index_map(
    index_array: np.ndarray,
    index_name: str,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "RdYlGn",
    site_name: str = "",
    date_str: str = "",
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (9, 7),
) -> plt.Figure:
    """Render a single spectral index as a diverging color map."""
    fig, ax = plt.subplots(figsize=figsize)

    arr = np.where(np.isfinite(index_array), index_array, np.nan)
    if vmin is None:
        vmin = float(np.nanpercentile(arr, 2))
    if vmax is None:
        vmax = float(np.nanpercentile(arr, 98))

    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
    plt.colorbar(im, ax=ax, label=index_name, shrink=0.7)

    title = f"{index_name}"
    if site_name:
        title += f"  |  {site_name.replace('_', ' ').title()}"
    if date_str:
        title += f"  |  {date_str}"
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Index map saved: %s", save_path)

    return fig


# ─── Time-series plots ────────────────────────────────────────────────────────

def plot_index_timeseries(
    timeseries: Dict[str, List[Tuple[str, float]]],
    site_name: str,
    title: str = "Spectral Index Time Series",
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (14, 8),
) -> plt.Figure:
    """
    Plot time-series of mean spectral index values for a site.

    Parameters
    ----------
    timeseries : dict
        Keys: index names. Values: list of (date_str 'YYYYMMDD', mean_value).
    site_name : str
    title : str
    save_path : Path, optional
    figsize : tuple

    Returns
    -------
    matplotlib Figure
    """
    index_colors = {
        "NDWI": "#0066CC",
        "NDCI": "#009933",
        "TI": "#CC6600",
        "NDVI": "#006600",
        "SWIR_Ratio": "#CC0066",
        "DII": "#9933CC",
        "NDTI": "#996633",
    }

    fig, ax = plt.subplots(figsize=figsize)

    for idx_name, values in timeseries.items():
        if not values:
            continue
        dates, vals = zip(*sorted(values, key=lambda x: x[0]))
        # Convert YYYYMMDD to ordinal for spacing
        import datetime
        x = [datetime.datetime.strptime(d, "%Y%m%d") for d in dates]
        color = index_colors.get(idx_name, "black")
        ax.plot(x, vals, marker="o", markersize=4, linewidth=1.5,
                label=idx_name, color=color)

    # Mark key bleaching events from the master guide timeline
    _add_bleaching_event_markers(ax)

    ax.set_xlabel("Date")
    ax.set_ylabel("Mean Index Value")
    ax.set_title(
        f"{title}\n{site_name.replace('_', ' ').title()}",
        fontsize=12, fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Time-series plot saved: %s", save_path)

    return fig


def _add_bleaching_event_markers(ax: plt.Axes) -> None:
    """Add vertical lines marking known major bleaching events."""
    import datetime

    events = {
        "2016 Mass Bleaching": datetime.datetime(2016, 3, 1),
        "2019 Pre-El Nino": datetime.datetime(2019, 6, 1),
        "2023 El Nino SST Peak": datetime.datetime(2023, 8, 1),
    }
    for label, dt in events.items():
        ax.axvline(dt, color="red", linestyle="--", alpha=0.5, linewidth=1)
        ax.text(dt, ax.get_ylim()[1] * 0.95, label,
                rotation=90, fontsize=7, color="red", alpha=0.7,
                va="top", ha="right")


# ─── Multi-year comparison grid ───────────────────────────────────────────────

def plot_yearly_comparison(
    year_maps: Dict[int, np.ndarray],
    site_name: str,
    index_name: str = "NDCI",
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (18, 4),
) -> plt.Figure:
    """
    Side-by-side comparison of a spectral index across multiple years.

    Parameters
    ----------
    year_maps : dict  {year: np.ndarray (H, W)}
    site_name : str
    index_name : str
    save_path : Path, optional

    Returns
    -------
    matplotlib Figure
    """
    years = sorted(year_maps.keys())
    n = len(years)
    fig, axes = plt.subplots(1, n, figsize=figsize, sharey=True)
    if n == 1:
        axes = [axes]

    # Common color scale across all years
    all_vals = np.concatenate([
        year_maps[yr].flatten() for yr in years
    ])
    vmin = float(np.nanpercentile(all_vals, 2))
    vmax = float(np.nanpercentile(all_vals, 98))

    for ax, yr in zip(axes, years):
        im = ax.imshow(
            year_maps[yr], cmap="RdYlGn",
            vmin=vmin, vmax=vmax, aspect="equal",
        )
        ax.set_title(str(yr), fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.colorbar(im, ax=axes, label=index_name, shrink=0.7, pad=0.02)
    fig.suptitle(
        f"{index_name} Annual Comparison — {site_name.replace('_', ' ').title()}",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Yearly comparison plot saved: %s", save_path)

    return fig


# ─── Class coverage bar chart ─────────────────────────────────────────────────

def plot_class_coverage_trends(
    coverage_history: Dict[int, Dict[str, float]],
    site_name: str,
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (12, 6),
) -> plt.Figure:
    """
    Stacked bar chart showing reef class cover percentage over years.

    Parameters
    ----------
    coverage_history : dict
        {year: {class_name: percentage}}
    site_name : str
    save_path : Path, optional

    Returns
    -------
    matplotlib Figure
    """
    years = sorted(coverage_history.keys())
    class_names = list(config.CLASS_COLORS.keys())

    fig, ax = plt.subplots(figsize=figsize)
    bottoms = np.zeros(len(years))

    for cls_name in class_names:
        values = [coverage_history[yr].get(cls_name, 0.0) for yr in years]
        color = config.CLASS_COLORS[cls_name]
        ax.bar(
            years, values, bottom=bottoms,
            color=color, label=cls_name.replace("_", " ").title(),
            edgecolor="white", linewidth=0.3,
        )
        bottoms += np.array(values)

    ax.set_xlabel("Year")
    ax.set_ylabel("Cover (%)")
    ax.set_title(
        f"Reef Class Cover Trends — {site_name.replace('_', ' ').title()}",
        fontsize=12, fontweight="bold",
    )
    ax.set_xticks(years)
    ax.set_xticklabels(years, rotation=45)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_ylim(0, 105)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Coverage trend plot saved: %s", save_path)

    return fig


# ─── RGB preview from band stack ─────────────────────────────────────────────

def plot_true_color(
    stack_path: Path,
    site_name: str = "",
    date_str: str = "",
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (8, 8),
) -> plt.Figure:
    """
    Display a true-colour (RGB) composite from the 13-band stack.
    Bands used: B04 (Red), B03 (Green), B02 (Blue).
    """
    with rasterio.open(stack_path) as src:
        r = src.read(config.BAND_INDEX["B04"] + 1).astype(np.float32)
        g = src.read(config.BAND_INDEX["B03"] + 1).astype(np.float32)
        b = src.read(config.BAND_INDEX["B02"] + 1).astype(np.float32)

    def stretch(band: np.ndarray) -> np.ndarray:
        p2, p98 = np.nanpercentile(band, [2, 98])
        return np.clip((band - p2) / (p98 - p2 + 1e-9), 0, 1)

    rgb = np.stack([stretch(r), stretch(g), stretch(b)], axis=-1)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(rgb, aspect="equal")

    title = "True Colour Composite (B04/B03/B02)"
    if site_name:
        title += f"\n{site_name.replace('_', ' ').title()}"
    if date_str:
        title += f"  |  {date_str}"
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("True-colour image saved: %s", save_path)

    return fig


# ─── Convenience wrapper ─────────────────────────────────────────────────────

def generate_all_figures(
    site_name: str,
    prediction_results: List[Tuple[str, np.ndarray]],
    index_timeseries: Dict[str, List[Tuple[str, float]]],
    coverage_history: Dict[int, Dict[str, float]],
) -> None:
    """
    Generate and save all standard ReefScan figures for a site.

    Parameters
    ----------
    site_name : str
    prediction_results : list of (date_str, prediction_map)
    index_timeseries : dict  {index_name: [(date_str, mean_val)]}
    coverage_history : dict  {year: {class_name: pct}}
    """
    figures_dir = config.FIGURES_DIR / site_name
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Classification maps for each year
    for date_str, pred_map in prediction_results:
        yr = date_str[:4] if len(date_str) >= 4 else date_str
        save_path = figures_dir / f"{site_name}_{date_str}_classification.png"
        plot_prediction_map(
            pred_map,
            site_name=site_name,
            date_str=f"{yr}-{date_str[4:6]}-{date_str[6:8]}" if len(date_str) == 8 else yr,
            save_path=save_path,
        )
        plt.close("all")

    # 2. Time-series of all indices
    if index_timeseries:
        ts_path = figures_dir / f"{site_name}_index_timeseries.png"
        plot_index_timeseries(index_timeseries, site_name, save_path=ts_path)
        plt.close("all")

    # 3. Class coverage trend
    if coverage_history:
        cov_path = figures_dir / f"{site_name}_class_coverage_trends.png"
        plot_class_coverage_trends(coverage_history, site_name, save_path=cov_path)
        plt.close("all")

    logger.info("All figures generated for %s -> %s", site_name, figures_dir)
