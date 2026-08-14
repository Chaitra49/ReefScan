# outputs/maps — Predicted Classification GeoTIFF Maps

This directory stores per-scene, per-site coral reef health classification
maps as GeoTIFFs. Each file is the spatial output of the ML classifier
run on a preprocessed Sentinel-2 stack.

## File naming

```
<site>_<YYYYMMDD>_prediction.tif
```

Example: `agatti_20160315_prediction.tif`

## Pixel values (class codes)

| Code | Class          | Colour  |
|------|----------------|---------|
|  0   | healthy_coral  | #00CC66 |
|  1   | bleached_coral | #FFFFFF |
|  2   | dead_coral     | #8B4513 |
|  3   | sand           | #F5DEB3 |
|  4   | algae          | #006400 |
|  5   | seagrass       | #228B22 |
|  6   | deep_water     | #00008B |
| -1   | masked (land)  | nodata  |

## CRS and resolution

- Coordinate Reference System: EPSG:4326 (WGS 84)
- Pixel resolution: 10 m × 10 m
- Compression: LZW

## How to generate

```bash
# Run the full pipeline for a site (requires trained model + .SAFE files):
python3 -m reefscan.main --site agatti --start-year 2016 --end-year 2024

# Or run the demo (synthetic data, no download needed):
python3 demo_quickstart.py
```

## Opening in QGIS

1. Layer → Add Layer → Add Raster Layer → select a .tif file
2. Layer Properties → Symbology → Paletted/Unique Values
3. Assign the colour codes from the table above
4. For time-series animation use the Temporal Controller panel

## Sub-directories

Maps are organised by site when the full pipeline is run:
```
outputs/maps/
├── agatti/
├── bangaram/
├── kavaratti/
├── havelock/
├── neil_island/
└── north_button/
```
