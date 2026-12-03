#!/usr/bin/env python3
"""Align every scene of the given splits with its masks once and store the result
as outputs/cache/<scene>.npz:

    channels  (3, H, W) float32   co-pol dB, cross-pol dB, co - cross dB (NaN = no data)
    target    (H, W) uint8        1 = ice, 0 = water
    valid     (H, W) bool         pixels used in the loss and the metrics
    wfield    (7, h, w) float32   weather predictors on a coarse copy of the grid (weather.py)
    wcount    (h, w) uint32       labelled pixels per coarse weather cell

The cache does not depend on the split or the model variant, so it is built once
and shared by all runs. Existing files are skipped unless --overwrite is given.

    python src/prepare_cache.py                       # every scene used by splits/*.json
    python src/prepare_cache.py --splits splits/bsearch.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from config import CACHE_DIR, IMAGES_DIR, MASKS_DIR, PAIRS_JSON, SPLITS_DIR, Config
import weather
from data_utils import build_channels, load_pair, load_pairs, target_and_valid


def scenes_of(split_files):
    images = []
    for f in split_files:
        d = json.loads(Path(f).read_text())
        for names in list(d["splits"].values()) + [d.get("holdout", [])]:
            images += [n for n in names if n not in images]
    return images


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=sorted(SPLITS_DIR.glob("*.json")))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    if not any(IMAGES_DIR.rglob("*.tif")) or not any(MASKS_DIR.rglob("*.tif")):
        raise SystemExit(f"no .tif files found; put the images in {IMAGES_DIR} "
                         f"and the masks in {MASKS_DIR}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pairs = {p["image"]: p for p in load_pairs(PAIRS_JSON)}
    images = scenes_of(args.splits)
    print(f"{len(images)} scenes -> {CACHE_DIR}")

    done = skipped = 0
    for i, img in enumerate(images, 1):
        out = CACHE_DIR / f"{Path(img).stem}.npz"
        if out.exists() and not args.overwrite:
            done += 1
            continue
        if img not in pairs:
            print(f"  [skip] {img}: not in {PAIRS_JSON.name}")
            skipped += 1
            continue
        try:
            sar, label, transform, crs = load_pair(pairs[img], IMAGES_DIR, MASKS_DIR)
        except FileNotFoundError as e:
            print(f"  [skip] {e}")
            skipped += 1
            continue
        chans = build_channels(sar, img, cfg.calibration)
        target, valid = target_and_valid(label, sar, chans, cfg.fill_dots_max_px)
        wfield = weather.field(weather.scene_date(img), transform, crs, valid.shape)
        np.savez_compressed(out, channels=chans, target=target.astype(np.uint8),
                            valid=valid.astype(bool), wfield=wfield,
                            wcount=weather.coarse_counts(valid))
        done += 1
        print(f"  [{i}/{len(images)}] {out.stem}  {chans.shape[1]}x{chans.shape[2]}  "
              f"labelled px={int(valid.sum()):,}")

    print(f"cached {done} scenes, skipped {skipped}")


if __name__ == "__main__":
    main()
