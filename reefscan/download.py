"""
ReefScan India - Download Module
Handles Copernicus Data Space Ecosystem (CDSE) authentication and Sentinel-2
scene retrieval.

NOTE: The old Copernicus Open Access Hub (apihub.copernicus.eu / SciHub) was
shut down at the end of October 2023. This module talks to the current
Copernicus Data Space Ecosystem instead, using its OData Catalogue API for
search and its "zipper" endpoint for downloads. No third-party API client
(e.g. sentinelsat) is required -- everything is done with plain `requests`.

Credentials should be set via environment variables COPERNICUS_USER and
COPERNICUS_PASSWORD (your normal https://dataspace.copernicus.eu/ login),
or passed explicitly.
"""

import logging
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import requests
from shapely.geometry import box

from reefscan import config

logger = logging.getLogger(__name__)

# ─── CDSE endpoints ───────────────────────────────────────────────────────────
TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
    "protocol/openid-connect/token"
)
CATALOGUE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD_URL = "https://zipper.dataspace.copernicus.eu/odata/v1/Products({product_id})/$value"


def _get_access_token() -> str:
    """Authenticate with CDSE and return a bearer access token."""
    user = config.COPERNICUS_USER
    password = config.COPERNICUS_PASSWORD

    if not user or not password:
        raise EnvironmentError(
            "Copernicus credentials not set. "
            "Set COPERNICUS_USER and COPERNICUS_PASSWORD (in your .env or "
            "as environment variables) to your dataspace.copernicus.eu login."
        )

    data = {
        "client_id": "cdse-public",
        "username": user,
        "password": password,
        "grant_type": "password",
    }

    response = requests.post(TOKEN_URL, data=data, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(
            f"CDSE authentication failed ({response.status_code}): {response.text}\n"
            "Double-check COPERNICUS_USER / COPERNICUS_PASSWORD match your "
            "https://dataspace.copernicus.eu/ account (this replaced the old "
            "Copernicus Open Access Hub login in 2023)."
        )

    logger.info("Authenticated with Copernicus Data Space Ecosystem.")
    return response.json()["access_token"]


def bbox_to_wkt(bbox: List[float]) -> str:
    """Convert a [min_lon, min_lat, max_lon, max_lat] bounding box to WKT."""
    return box(*bbox).wkt


def search_scenes(
    site_name: str,
    start_year: int,
    end_year: int,
    max_cloud: int = config.MAX_CLOUD_COVER,
) -> Dict[str, dict]:
    """
    Query the CDSE catalogue for available Sentinel-2 Level-2A scenes for a
    site and date range.

    Parameters
    ----------
    site_name : str
        Key from config.SITES (e.g. 'agatti').
    start_year : int
        First year to search (inclusive).
    end_year : int
        Last year to search (inclusive).
    max_cloud : int
        Maximum cloud cover percentage.

    Returns
    -------
    dict
        Dict of products keyed by product Id, each value the raw CDSE
        product record (has at least 'Id' and 'Name').
    """
    site = config.SITES[site_name]
    footprint = bbox_to_wkt(site["bbox"])
    tile_id = site["sentinel_tile"]

    date_start = f"{start_year}-01-01T00:00:00.000Z"
    date_end = f"{end_year}-12-31T23:59:59.999Z"

    logger.info(
        "Searching scenes for %s | %s-%s | cloud <= %d%%",
        site_name, start_year, end_year, max_cloud,
    )

    filter_str = (
        f"Collection/Name eq 'SENTINEL-2' and "
        f"contains(Name,'MSIL2A') and "
        f"contains(Name,'T{tile_id}') and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;{footprint}') and "
        f"ContentDate/Start gt {date_start} and "
        f"ContentDate/Start lt {date_end} and "
        f"Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover' "
        f"and att/OData.CSC.DoubleAttribute/Value le {max_cloud})"
    )

    params = {
        "$filter": filter_str,
        "$orderby": "ContentDate/Start asc",
        "$top": 100,
    }

    response = requests.get(CATALOGUE_URL, params=params, timeout=60)
    response.raise_for_status()
    results = response.json().get("value", [])

    products = {p["Id"]: p for p in results}
    logger.info("Found %d scenes for %s.", len(products), site_name)
    return products


def download_scenes(
    products: Dict[str, dict],
    output_dir: Optional[Path] = None,
    limit: Optional[int] = None,
) -> List[Path]:
    """
    Download Sentinel-2 scenes from CDSE and unzip them into .SAFE folders.

    Parameters
    ----------
    products : dict
        Product dict as returned by search_scenes(), keyed by product Id.
    output_dir : Path, optional
        Directory to save .SAFE folders. Defaults to config.RAW_DIR.
    limit : int, optional
        Maximum number of scenes to download (useful for testing).

    Returns
    -------
    list of Path
        Paths to the downloaded .SAFE folders.
    """
    output_dir = output_dir or config.RAW_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    items = list(products.items())
    if limit:
        items = items[:limit]

    if not items:
        logger.info("No scenes to download.")
        return sorted(output_dir.glob("*.SAFE"))

    token = _get_access_token()
    headers = {"Authorization": f"Bearer {token}"}

    logger.info("Downloading %d scenes to %s ...", len(items), output_dir)

    for product_id, product in items:
        name = product.get("Name", product_id)
        safe_name = name if name.endswith(".SAFE") else f"{name}.SAFE"
        zip_path = output_dir / f"{name}.zip"
        safe_path = output_dir / safe_name

        if safe_path.exists():
            logger.info("Already downloaded, skipping: %s", safe_name)
            continue

        url = DOWNLOAD_URL.format(product_id=product_id)
        logger.info("Downloading %s ...", name)

        with requests.get(url, headers=headers, stream=True, timeout=None) as r:
            if r.status_code == 401:
                # Token can expire on very long downloads; refresh once and retry.
                token = _get_access_token()
                headers = {"Authorization": f"Bearer {token}"}
                r = requests.get(url, headers=headers, stream=True, timeout=None)
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

        logger.info("Extracting %s ...", zip_path.name)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(output_dir)
        zip_path.unlink()

    safe_dirs = sorted(output_dir.glob("*.SAFE"))
    logger.info("Download complete. %d .SAFE folders found.", len(safe_dirs))
    return safe_dirs


def list_local_scenes(site_name: str, raw_dir: Optional[Path] = None) -> List[Path]:
    """
    Return all .SAFE folders already downloaded for a given site.
    Filters by the site's Sentinel-2 tile ID embedded in the filename.
    """
    raw_dir = raw_dir or config.RAW_DIR
    tile_id = config.SITES[site_name]["sentinel_tile"]
    scenes = sorted(raw_dir.glob(f"*_T{tile_id}_*.SAFE"))
    logger.info("Found %d local scenes for %s.", len(scenes), site_name)
    return scenes


def get_band_paths(safe_dir: Path) -> dict:
    """
    Return a dict mapping band name -> Path for all JP2 band files inside a
    Level-2A .SAFE folder.

    The Level-2A folder structure:
    <SAFE>/GRANULE/<ID>/IMG_DATA/R10m/  -- 10m bands (B02, B03, B04, B08)
    <SAFE>/GRANULE/<ID>/IMG_DATA/R20m/  -- 20m bands
    <SAFE>/GRANULE/<ID>/IMG_DATA/R60m/  -- 60m bands
    """
    band_paths = {}
    resolution_map = {
        "R10m": config.BANDS_10M,
        "R20m": config.BANDS_20M,
        "R60m": config.BANDS_60M,
    }

    for res_folder, band_names in resolution_map.items():
        img_dirs = list(safe_dir.glob(f"GRANULE/*/IMG_DATA/{res_folder}"))
        if not img_dirs:
            logger.warning("No %s folder found in %s", res_folder, safe_dir.name)
            continue

        img_dir = img_dirs[0]
        for band in band_names:
            # Sentinel-2 JP2 filenames contain band name as suffix: *_B02_10m.jp2
            matches = list(img_dir.glob(f"*_{band}_*.jp2"))
            if matches:
                band_paths[band] = matches[0]
            else:
                logger.warning("Band %s not found in %s", band, img_dir)

    return band_paths


def parse_scene_date(safe_dir: Path) -> str:
    """
    Extract the acquisition date string (YYYYMMDD) from a .SAFE folder name.
    Example: S2A_MSIL2A_20160315T053851_... -> '20160315'
    """
    name = safe_dir.stem  # remove .SAFE
    parts = name.split("_")
    for part in parts:
        if len(part) >= 15 and part[8] == "T" and part[:8].isdigit():
            return part[:8]
    # Fallback: try position 2
    if len(parts) > 2 and len(parts[2]) >= 8:
        return parts[2][:8]
    return "unknown"