"""Read one SAR image and its masks onto a common grid and build the model inputs.

All rasters are EPSG:32618. Masks are merged and cropped to their labelled
bounding box at 10 m, and the SAR image is warped onto that grid.

Images: 2 bands, linear Gamma0, band 1 = VV (co-pol), band 2 = VH (cross-pol), NaN = no data.
Mask values: 0 = water, 1 = ice, 2 = other, 255 = nodata.
"""

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge as rio_merge
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, transform as window_transform

MASK_NODATA = 255
TARGET_RES = (10.0, 10.0)



def load_pairs(pairs_json):
    return json.loads(Path(pairs_json).read_text())["pairs"]


def find_file(root, name):
    hits = list(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def _labelled_bbox(mask):
    rows = np.any(mask != MASK_NODATA, axis=1)
    cols = np.any(mask != MASK_NODATA, axis=0)
    if not rows.any():
        return None
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    return int(r0), int(r1), int(c0), int(c1)


def load_pair(pair, images_dir, masks_dir, n_bands=2):
    """Return (sar, label, transform, crs) on the labelled bbox of the merged masks.

    sar:   (2, H, W) float32 linear Gamma0 [VV, VH], NaN where the image has no data
    label: (H, W) uint8 mask values
    transform, crs: georeference of that grid
    """
    image_path = find_file(images_dir, pair["image"])
    mask_paths = [find_file(masks_dir, m["mask"]) for m in pair["masks"]]

    srcs = [rasterio.open(p) for p in mask_paths]
    try:
        # res is explicit so a 30 m Landsat mask does not pull the pair onto a 30 m grid
        mosaic, out_tf = rio_merge(srcs, nodata=MASK_NODATA, method="first", res=TARGET_RES)
        crs = srcs[0].crs
    finally:
        for s in srcs:
            s.close()
    merged = mosaic[0]

    bb = _labelled_bbox(merged)
    if bb is None:
        raise ValueError(f"no labelled pixels for {pair['image']}")
    r0, r1, c0, c1 = bb
    win = Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1)
    label = merged[r0:r1 + 1, c0:c1 + 1].astype(np.uint8)
    transform = window_transform(win, out_tf)

    with rasterio.open(image_path) as img:
        with WarpedVRT(img, crs=crs, transform=transform,
                       width=int(win.width), height=int(win.height),
                       resampling=Resampling.bilinear) as vrt:
            sar = np.stack([vrt.read(b).astype("float32") for b in range(1, n_bands + 1)])
        nodata = img.nodata

    if nodata is not None and np.isfinite(nodata):
        sar[sar == nodata] = np.nan
    return sar, label, transform, crs


def to_db(band):
    out = np.full(band.shape, np.nan, dtype=np.float32)
    pos = np.isfinite(band) & (band > 0)
    out[pos] = 10.0 * np.log10(band[pos])
    return out


def build_channels(sar):
    """(3, H, W) float32: co-pol dB, cross-pol dB, co - cross dB."""
    co, cross = to_db(sar[0]), to_db(sar[1])
    return np.stack([co, cross, co - cross]).astype(np.float32)


def fill_small_invalid(target, valid, max_px):
    """Give isolated unlabelled specks (<= max_px pixels) the class of the nearest
    labelled pixel. Larger gaps (nodata, clouds, land) stay unlabelled."""
    if max_px <= 0 or not valid.any() or valid.all():
        return target, valid
    from scipy import ndimage
    inv = ~valid
    lab, _ = ndimage.label(inv)
    sizes = np.bincount(lab.ravel())
    fill = inv & (sizes[lab] <= max_px)
    if not fill.any():
        return target, valid
    idx = ndimage.distance_transform_edt(inv, return_distances=False, return_indices=True)
    target, valid = target.copy(), valid.copy()
    target[fill] = target[tuple(idx)][fill]
    valid[fill] = True
    return target, valid


def target_and_valid(label, sar, chans, fill_dots_max_px=0):
    """Binary target (ice = 1) and the mask of pixels used for loss and metrics:
    label is 0 or 1 and every SAR band and input channel is finite."""
    target = (label == 1).astype(np.float32)
    valid = ((label == 0) | (label == 1)) & np.isfinite(sar).all(axis=0) \
        & np.isfinite(chans).all(axis=0)
    return fill_small_invalid(target, valid, fill_dots_max_px)
