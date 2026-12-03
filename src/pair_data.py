#!/usr/bin/env python3
"""Pair every SAR image in data/images with the masks in data/masks and write
data/pairs.json, the input of split.py and prepare_cache.py.

An image is paired with every mask acquired within --max-gap-days. The masks
are merged onto a 10 m grid and cropped to their labelled bounding box; pairs
where the image covers less than --min-overlap-pct of the labelled pixels are
dropped. Files can sit directly in data/images and data/masks or in subfolders.

    python src/pair_data.py
"""

import argparse
import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge as rio_merge
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, transform as window_transform

from config import IMAGES_DIR, MASKS_DIR, PAIRS_JSON
from data_utils import MASK_NODATA, TARGET_RES

PX_PER_KM2 = 1e4

# Sentinel-1/2 names carry "_20170308T224354_", Landsat names "_20170308_02_T1"
DATE_RE = re.compile(r"_(\d{8})T")
DATE_RE_LANDSAT = re.compile(r"_(\d{8})_\d{2}_T\d")
TILE_RE = re.compile(r"_(T\d{2}[A-Z]{3})_")
TILE_RE_LANDSAT = re.compile(r"_(\d{3})(\d{3})_\d{8}_\d{2}_T\d")


def parse_date(name):
    m = DATE_RE.search(name) or DATE_RE_LANDSAT.search(name)
    if not m:
        return None
    s = m.group(1)
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def parse_tile(name):
    """MGRS tile for Sentinel-2, WRS-2 path/row for Landsat."""
    m = TILE_RE.search(name)
    if m:
        return m.group(1)
    m = TILE_RE_LANDSAT.search(name)
    return f"P{m.group(1)}R{m.group(2)}" if m else "?"


def scan(root):
    items = []
    for p in sorted(Path(root).rglob("*.tif")):
        d = parse_date(p.name)
        if d is None:
            print(f"  [warn] no date in {p.name}, skipped")
            continue
        items.append({"path": p, "name": p.name, "date": d, "tile": parse_tile(p.name)})
    return items


def merged_stats(mask_paths, image_path):
    """Class counts of the merged masks on their labelled bbox and the number of
    labelled pixels that the image covers."""
    srcs = [rasterio.open(p) for p in mask_paths]
    try:
        mosaic, out_tf = rio_merge(srcs, nodata=MASK_NODATA, method="first", res=TARGET_RES)
        crs = srcs[0].crs
    finally:
        for s in srcs:
            s.close()
    merged = mosaic[0]
    labelled = merged <= 2
    if not labelled.any():
        return None
    rows, cols = np.any(labelled, axis=1), np.any(labelled, axis=0)
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    win = Window(int(c0), int(r0), int(c1 - c0 + 1), int(r1 - r0 + 1))
    crop = merged[r0:r1 + 1, c0:c1 + 1]
    counts = np.bincount(crop.ravel(), minlength=256)

    with rasterio.open(image_path) as img:
        with WarpedVRT(img, crs=crs, transform=window_transform(win, out_tf),
                       width=int(win.width), height=int(win.height),
                       resampling=Resampling.nearest) as vrt:
            band = vrt.read(1).astype("float32")
        nodata = img.nodata if img.nodata is not None else 0.0
    covered = (crop <= 2) & np.isfinite(band) & (band != nodata)
    return {"class0": int(counts[0]), "class1": int(counts[1]), "class2": int(counts[2]),
            "overlap_px": int(covered.sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-gap-days", type=int, default=2)
    ap.add_argument("--min-overlap-pct", type=float, default=5.0)
    ap.add_argument("--out", default=str(PAIRS_JSON))
    args = ap.parse_args()

    images, masks = scan(IMAGES_DIR), scan(MASKS_DIR)
    print(f"images={len(images)} masks={len(masks)}")
    if not images or not masks:
        raise SystemExit(f"put the SAR images in {IMAGES_DIR} and the masks in {MASKS_DIR}")

    pairs, n_no_mask, n_dropped = [], 0, 0
    for k, img in enumerate(images, 1):
        cand = sorted((m for m in masks if abs((m["date"] - img["date"]).days) <= args.max_gap_days),
                      key=lambda m: m["name"])
        if not cand:
            n_no_mask += 1
            continue
        st = merged_stats([m["path"] for m in cand], img["path"])
        if st is None:
            n_dropped += 1
            continue
        valid_px = st["class0"] + st["class1"] + st["class2"]
        pct = 100.0 * st["overlap_px"] / max(valid_px, 1)
        keep = pct >= args.min_overlap_pct
        print(f"  [{k}/{len(images)}] {img['name'][:45]}  masks={len(cand)} "
              f"overlap={pct:5.1f}%  {'kept' if keep else 'dropped'}")
        if not keep:
            n_dropped += 1
            continue
        pairs.append({
            "image": img["name"],
            "image_date": img["date"].isoformat(),
            "masks": [{"mask": m["name"], "mask_date": m["date"].isoformat(), "tile": m["tile"],
                       "gap_days": abs((m["date"] - img["date"]).days)} for m in cand],
            "n_masks": len(cand),
            "tiles": ",".join(sorted({m["tile"] for m in cand})),
            "mask_valid_px": valid_px,
            "overlap_px": st["overlap_px"],
            "overlap_pct_of_mask": round(pct, 2),
            "overlap_area_km2": round(st["overlap_px"] / PX_PER_KM2, 3),
            "merged_class0": st["class0"],
            "merged_class1": st["class1"],
            "merged_class2": st["class2"],
        })

    pairs.sort(key=lambda p: (p["image_date"], p["image"]))
    out = {"max_gap_days": args.max_gap_days, "min_overlap_pct": args.min_overlap_pct,
           "pairs": pairs}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"kept {len(pairs)} pairs (dropped {n_dropped}, no mask {n_no_mask}) -> {args.out}")


if __name__ == "__main__":
    main()
