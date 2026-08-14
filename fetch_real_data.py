"""
ReefScan India — Real Sentinel-2 Data Fetcher
==============================================
Downloads actual Sentinel-2 L2A scenes from Copernicus Data Space
for Agatti Island (or any configured site) and generates:
  - True-colour RGB preview (what you see in the browser)
  - False-colour composite (NIR/Red/Green — highlights reef structure)
  - All 7 spectral index maps on real data
  - Saves GeoTIFFs you can open in QGIS

Uses the NEW Copernicus Data Space STAC/OData API (replaced old hub in 2023).

Run:
    python3 fetch_real_data.py --site agatti --year 2016
"""

import argparse
import logging
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Load .env credentials BEFORE anything else
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

_user = os.environ.get("COPERNICUS_USER", "")
_pwd  = os.environ.get("COPERNICUS_PASSWORD", "")
assert _user and _pwd, "Set COPERNICUS_USER and COPERNICUS_PASSWORD in .env"

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("fetch")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import requests
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from reefscan import config
from reefscan.indices import (
    ndwi, ndci, turbidity_index, ndti,
    swir_ratio, ndvi, depth_invariant_index,
)


# ─── Copernicus Data Space API endpoints ─────────────────────────────────────
CDSE_STAC_SEARCH = "https://catalogue.dataspace.copernicus.eu/stac/search"
CDSE_TOKEN       = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_ODATA       = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE_DL          = "https://download.dataspace.copernicus.eu/odata/v1/Products"


def get_access_token(user: str, password: str) -> str:
    """Get a short-lived OAuth2 access token from Copernicus Data Space."""
    resp = requests.post(
        CDSE_TOKEN,
        data={
            "client_id": "cdse-public",
            "grant_type": "password",
            "username": user,
            "password": password,
        },
        timeout=30,
    )
    resp.raise_for_status()
    token = resp.json()["access_token"]
    log.info("Access token obtained.")
    return token


def search_scenes(site_name: str, year: int, max_cloud: int = 10) -> list:
    """
    Search Copernicus Data Space STAC endpoint for Sentinel-2 L2A scenes over a site.
    """
    bbox = config.SITES[site_name]["bbox"]   # [min_lon, min_lat, max_lon, max_lat]

    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox,
        "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z",
        "limit": 100,
    }

    log.info("Searching Copernicus Data Space for %s / %d (cloud <= %d%%) ...", site_name, year, max_cloud)

    try:
        resp = requests.post(CDSE_STAC_SEARCH, json=payload, timeout=30)
        if resp.status_code == 200:
            features = resp.json().get("features", [])
            scenes = []
            for f in features:
                props = f.get("properties", {})
                cloud = props.get("eo:cloud_cover", 99)
                if cloud > max_cloud:
                    continue
                scenes.append({
                    "id":    f["id"],
                    "name":  props.get("title", f["id"]),
                    "date":  props.get("datetime", "")[:10],
                    "cloud": cloud,
                    "links": f.get("assets", {}),
                })
            if scenes:
                scenes.sort(key=lambda s: s["cloud"])
                log.info("Found %d Sentinel-2 L2A scenes with cloud <= %d%%.", len(scenes), max_cloud)
                return scenes
    except Exception as e:
        log.warning("STAC search error (%s), falling back to OData API search...", e)

    log.info("Falling back to Copernicus OData API search...")
    return _search_odata(site_name, year, max_cloud)




def _search_odata(site_name: str, year: int, max_cloud: int) -> list:
    """Fallback: CDSE OData API search with tile filtering."""
    site = config.SITES[site_name]
    tile_id = site["sentinel_tile"]

    filter_str = (
        f"Collection/Name eq 'SENTINEL-2' and "
        f"contains(Name,'MSIL2A') and "
        f"contains(Name,'T{tile_id}') and "
        f"ContentDate/Start ge {year}-01-01T00:00:00.000Z and "
        f"ContentDate/Start le {year}-12-31T23:59:59.000Z"
    )
    params = {
        "$filter": filter_str,
        "$orderby": "ContentDate/Start asc",
        "$top": 50,
    }
    resp = requests.get(CDSE_ODATA, params=params, timeout=30)
    resp.raise_for_status()
    items = resp.json().get("value", [])
    scenes = []
    for item in items:
        cloud = next(
            (a["Value"] for a in item.get("Attributes", [])
             if a.get("Name") == "cloudCover"), 99
        )
        if cloud <= max_cloud:
            scenes.append({
                "id":    item["Id"],
                "name":  item["Name"],
                "date":  item["ContentDate"]["Start"][:10],
                "cloud": cloud,
            })
    log.info("OData tile search (T%s): found %d scenes (cloud <= %d%%).", tile_id, len(scenes), max_cloud)
    return scenes



def download_scene(scene_id: str, scene_name: str,
                   token: str, out_dir: Path) -> Path:
    """Download a single .SAFE product zip from CDSE."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{scene_name}.zip"

    if zip_path.exists():
        log.info("Already downloaded: %s", zip_path.name)
        return zip_path

    # If scene_id is not a GUID, look up GUID by exact .SAFE name
    if "-" not in scene_id:
        safe_name = scene_name if scene_name.endswith(".SAFE") else f"{scene_name}.SAFE"
        lookup_resp = requests.get(
            CDSE_ODATA,
            params={"$filter": f"Name eq '{safe_name}'"},
            timeout=30,
        )
        if lookup_resp.status_code == 200:
            val = lookup_resp.json().get("value", [])
            if val:
                scene_id = val[0]["Id"]
                log.info("Resolved product GUID: %s", scene_id)

    url = f"{CDSE_DL}({scene_id})/$value"
    headers = {"Authorization": f"Bearer {token}"}

    log.info("Downloading %s ...", scene_name)
    with requests.get(url, headers=headers, stream=True, timeout=300) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = 100 * downloaded / total
                    print(f"\r  Progress: {pct:.1f}%  ({downloaded/1e6:.0f} MB)", end="")
    print()
    log.info("Downloaded: %s (%.0f MB)", zip_path.name, zip_path.stat().st_size / 1e6)
    return zip_path



def extract_zip(zip_path: Path) -> Path:
    """Extract .zip to same directory, return path to .SAFE folder."""
    import zipfile
    out_dir = zip_path.parent
    log.info("Extracting %s ...", zip_path.name)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    safe_dirs = list(out_dir.glob("*.SAFE"))
    if not safe_dirs:
        raise FileNotFoundError("No .SAFE folder found after extraction.")
    return safe_dirs[0]


# ─── Band reading from .SAFE ─────────────────────────────────────────────────

def read_band_from_safe(safe_dir: Path, band_name: str,
                        bbox: list) -> np.ndarray:
    """
    Read a single band from a .SAFE folder, crop to bbox, return float32 array.
    """
    from rasterio.mask import mask as rio_mask
    from shapely.geometry import box, mapping

    res = "R10m" if band_name in config.BANDS_10M else \
          "R20m" if band_name in config.BANDS_20M else "R60m"

    pattern = f"*_{band_name}_{res.replace('R','').replace('m','m')}.jp2"
    candidates = list(safe_dir.glob(f"GRANULE/*/IMG_DATA/{res}/{pattern}"))
    if not candidates:
        # Try without resolution suffix
        candidates = list(safe_dir.glob(f"GRANULE/*/IMG_DATA/{res}/*_{band_name}_*.jp2"))
    if not candidates:
        log.warning("Band %s not found in %s", band_name, safe_dir.name)
        return None

    geom = mapping(box(*bbox))
    with rasterio.open(candidates[0]) as src:
        try:
            data, _ = rio_mask(src, [geom], crop=True, filled=True, nodata=0)
            return (data[0].astype(np.float32) / 10000.0)
        except Exception as e:
            log.warning("Could not crop band %s: %s — reading full tile", band_name, e)
            return (src.read(1).astype(np.float32) / 10000.0)


# ─── Visualisation ───────────────────────────────────────────────────────────

def stretch(arr: np.ndarray, p_low=2, p_high=98) -> np.ndarray:
    """Percentile stretch to [0,1] for display."""
    lo = np.nanpercentile(arr, p_low)
    hi = np.nanpercentile(arr, p_high)
    return np.clip((arr - lo) / (hi - lo + 1e-9), 0, 1)


def save_true_colour(bands: dict, site_name: str, date_str: str,
                     out_dir: Path) -> None:
    """Save a true-colour (B04/B03/B02) composite PNG."""
    rgb = np.stack([
        stretch(bands["B04"]),
        stretch(bands["B03"]),
        stretch(bands["B02"]),
    ], axis=-1)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(rgb, aspect="equal")
    ax.set_title(
        f"True Colour Composite (B04/B03/B02)\n"
        f"{site_name.replace('_',' ').title()}  |  {date_str}",
        fontsize=13, fontweight="bold",
    )
    ax.axis("off")
    plt.tight_layout()
    p = out_dir / f"{site_name}_{date_str}_true_colour.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: %s", p.name)


def save_false_colour(bands: dict, site_name: str, date_str: str,
                      out_dir: Path) -> None:
    """
    False colour composite: NIR(B08) / Red(B04) / Green(B03)
    Healthy reef = bright red/orange, water = blue/cyan, sand = pale
    """
    rgb = np.stack([
        stretch(bands["B08"]),   # NIR -> Red channel
        stretch(bands["B04"]),   # Red -> Green channel
        stretch(bands["B03"]),   # Green -> Blue channel
    ], axis=-1)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(rgb, aspect="equal")
    ax.set_title(
        f"False Colour Composite (NIR/Red/Green)\n"
        f"{site_name.replace('_',' ').title()}  |  {date_str}\n"
        "Vegetation/seagrass=Red  |  Coral/sand=Pink/White  |  Water=Blue",
        fontsize=11, fontweight="bold",
    )
    ax.axis("off")
    plt.tight_layout()
    p = out_dir / f"{site_name}_{date_str}_false_colour.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: %s", p.name)


def save_all_index_maps(indices: dict, site_name: str,
                        date_str: str, out_dir: Path) -> None:
    """Save all 7 spectral index maps on real data."""
    INDEX_META = {
        "NDWI":       {"cmap": "Blues",    "vmin": -0.3, "vmax": 0.8,
                       "desc": "Water index (high = clear deep water)"},
        "NDCI":       {"cmap": "RdYlGn_r", "vmin": -0.3, "vmax": 0.4,
                       "desc": "Chlorophyll (high = algal overgrowth / bleaching)"},
        "TI":         {"cmap": "YlOrRd",   "vmin": 0,    "vmax": 10,
                       "desc": "Turbidity (high = murky / sediment stress)"},
        "NDTI":       {"cmap": "YlOrBr",   "vmin": -0.3, "vmax": 0.3,
                       "desc": "Normalised turbidity index"},
        "SWIR_Ratio": {"cmap": "PuOr",     "vmin": 0.5,  "vmax": 2.5,
                       "desc": "SWIR ratio (reef vs land-derived sediment)"},
        "NDVI":       {"cmap": "RdYlGn",   "vmin": -0.4, "vmax": 0.6,
                       "desc": "Vegetation (high = seagrass / algae)"},
        "DII":        {"cmap": "coolwarm", "vmin": -2,   "vmax": 2,
                       "desc": "Depth-invariant index (depth-corrected substrate)"},
    }

    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    axes = axes.flatten()

    for ax, (name, arr) in zip(axes, indices.items()):
        meta  = INDEX_META.get(name, {"cmap": "viridis", "vmin": None,
                                      "vmax": None, "desc": ""})
        clean = np.where(np.isfinite(arr), arr, np.nan)
        im    = ax.imshow(clean, cmap=meta["cmap"],
                          vmin=meta["vmin"], vmax=meta["vmax"],
                          aspect="equal")
        plt.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
        ax.set_title(name, fontsize=14, fontweight="bold")
        ax.set_xlabel(meta["desc"], fontsize=8)
        ax.axis("off")

    axes[7].axis("off")
    axes[7].text(0.5, 0.5,
                 f"Site: {site_name.replace('_',' ').title()}\n"
                 f"Date: {date_str}\n"
                 f"Source: Copernicus Sentinel-2 L2A\n"
                 f"Resolution: 10m",
                 transform=axes[7].transAxes,
                 ha="center", va="center", fontsize=11,
                 bbox=dict(boxstyle="round", facecolor="#E8F4F8", alpha=0.8))

    fig.suptitle(
        f"ReefScan India — Spectral Indices on Real Sentinel-2 Data\n"
        f"{site_name.replace('_',' ').title()}  |  {date_str}  |  Copernicus L2A",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout()
    p = out_dir / f"{site_name}_{date_str}_spectral_indices.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: %s", p.name)


# ─── Main ────────────────────────────────────────────────────────────────────

def run(site_name: str, year: int, max_cloud: int = 10,
        download: bool = True) -> None:

    site    = config.SITES[site_name]
    bbox    = site["bbox"]
    out_dir = config.FIGURES_DIR / "real_data" / site_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Search
    scenes = search_scenes(site_name, year, max_cloud)
    if not scenes:
        log.error("No scenes found. Try a different year or higher cloud limit.")
        return

    log.info("\nAvailable scenes:")
    for i, s in enumerate(scenes[:10]):
        log.info("  [%d]  %s  cloud=%.1f%%", i, s["date"], s["cloud"])

    # Pick the clearest scene
    best = min(scenes, key=lambda s: s["cloud"])
    log.info("\nBest scene: %s  (cloud=%.1f%%)", best["date"], best["cloud"])

    safe_dir = None
    if download:
        try:
            token    = get_access_token(_user, _pwd)
            zip_path = download_scene(
                best["id"], best["name"], token,
                config.RAW_DIR / site_name,
            )
            safe_dir = extract_zip(zip_path)
            log.info(".SAFE folder: %s", safe_dir)
        except Exception as e:
            log.error("Download failed: %s", e)
            log.info("Tip: You can also download manually from "
                     "https://browser.dataspace.copernicus.eu/ "
                     "and place the .SAFE folder in data/raw/%s/", site_name)
            return
    else:
        # Look for an existing .SAFE in raw dir
        existing = list((config.RAW_DIR / site_name).glob("*.SAFE"))
        if existing:
            safe_dir = existing[0]
            log.info("Using existing .SAFE: %s", safe_dir.name)
        else:
            log.error("No local .SAFE folder found. Run without --no-download first.")
            return

    # 2. Build aligned 10m band stack GeoTIFF
    from reefscan.preprocess import build_band_stack
    log.info("Building 10m band stack for %s ...", safe_dir.name)
    stack_path = build_band_stack(safe_dir, site_name, output_dir=config.PROCESSED_DIR)
    log.info("Saved 10m band stack to %s", stack_path)

    # 3. Read 10m aligned bands & compute indices
    with rasterio.open(stack_path) as src:
        def get_10m_band(name):
            idx = config.BAND_INDEX[name] + 1
            return src.read(idx).astype(np.float32)

        bands = {b: get_10m_band(b) for b in ["B02", "B03", "B04", "B05", "B08", "B11", "B12"]}

    log.info("Computing spectral indices ...")
    B02 = bands["B02"]
    B03 = bands["B03"]
    B04 = bands["B04"]
    B05 = bands["B05"]
    B08 = bands["B08"]
    B11 = bands["B11"]
    B12 = bands["B12"]


    indices = {
        "NDWI":       ndwi(B03, B08),
        "NDCI":       ndci(B05, B04),
        "TI":         turbidity_index(B03, B08),
        "NDTI":       ndti(B04, B03),
        "SWIR_Ratio": swir_ratio(B11, B12),
        "NDVI":       ndvi(B08, B04),
        "DII":        depth_invariant_index(B02, B03),
    }
    for name, arr in indices.items():
        log.info("  %-12s mean=%.4f", name, float(np.nanmean(arr)))

    # 4. Generate figures
    date_str = best["date"].replace("-", "")
    log.info("Generating figures -> %s", out_dir)

    save_true_colour(bands, site_name, date_str, out_dir)
    save_false_colour(bands, site_name, date_str, out_dir)
    save_all_index_maps(indices, site_name, date_str, out_dir)

    log.info("\nDone! Open: %s", out_dir)
    print(f"\n{'='*60}")
    print(f"  Real data figures saved to:")
    print(f"  {out_dir}")
    print(f"\n  Files generated:")
    for f in sorted(out_dir.glob("*.png")):
        print(f"    {f.name}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch real Sentinel-2 data from Copernicus & generate index maps."
    )
    parser.add_argument("--site", default="agatti",
                        choices=list(config.SITES.keys()),
                        help="Target island (default: agatti)")
    parser.add_argument("--year", type=int, default=2020,
                        help="Year to fetch (default: 2020)")
    parser.add_argument("--cloud", type=int, default=10,
                        help="Max cloud cover %% (default: 10)")
    parser.add_argument("--no-download", action="store_true",
                        help="Skip download, use existing .SAFE in data/raw/")
    args = parser.parse_args()

    run(
        site_name=args.site,
        year=args.year,
        max_cloud=args.cloud,
        download=not args.no_download,
    )


if __name__ == "__main__":
    main()
