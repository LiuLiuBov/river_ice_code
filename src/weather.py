"""Weather predictors on the native Open-Meteo grid (~9 km), mapped onto the SAR grid.

data/weather/grid/ holds the daily series of every grid cell within about one
cell of the river (fetch_weather.py downloads them). For an acquisition day the
predictors are computed in each cell, interpolated linearly between the cell
centres onto a coarse copy of the scene grid (FACTOR SAR pixels per side), and
stored with the scene in the cache.

The model still takes one weather vector per 320 x 320 window: the mean of the
field over the labelled pixels under that window (window_mean).
"""

import csv
import functools
import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from config import WEATHER_GRID_DIR

FACTOR = 32   # SAR pixels per side of a coarse weather cell (320 m at 10 m pixels)

# every predictor any model uses; the cache stores all of them in this order
FEATURES = ("t_mean_d0", "t_mean_7d", "fdd_accum_since_nov1", "fdd_30d", "h_ice_cm",
            "snowfall_7d", "snow_depth_d0_m")

# Degree-day ice-thickness proxy, starting at 0 cm on 1 November:
# freezing day  h <- sqrt(h^2 + A^2 * FDD),  thawing day  h <- max(0, h - B * TDD)
ICE_A_CM = 2.0
ICE_B_CM = 0.8


@functools.lru_cache(maxsize=1)
def cells():
    """[(id, lat, lon)] of the grid cells."""
    meta = json.loads((WEATHER_GRID_DIR / "cells.json").read_text())
    return [(c["id"], c["lat"], c["lon"]) for c in meta["cells"]]


@functools.lru_cache(maxsize=1)
def _series():
    """{cell id: {"YYYY-MM-DD": {variable: value or None}}}, all seasons together."""
    out = {}
    for cid, _, _ in cells():
        rows = {}
        for f in sorted((WEATHER_GRID_DIR / "series").glob(f"{cid}_*.csv")):
            with open(f, newline="") as fh:
                for r in csv.DictReader(fh):
                    day = r.pop("date")
                    rows[day] = {k: float(v) if v not in ("", "None") else None for k, v in r.items()}
        if not rows:
            raise FileNotFoundError(f"no daily series for cell {cid} in {WEATHER_GRID_DIR / 'series'}")
        out[cid] = rows
    return out


def predictors(daily, on):
    """Predictors of one grid cell for acquisition day `on`.

    daily: {"YYYY-MM-DD": {variable: value}} of that cell.
    Windows include the acquisition day; the rounding matches the values used in the paper.
    """
    def get(day, key):
        r = daily.get(day.isoformat())
        return None if r is None else r.get(key)

    def last(key, n):
        vals = [get(on - timedelta(days=k), key) for k in range(n)]
        return [v for v in vals if v is not None]

    # season accumulations from 1 November
    fdd = h_ice = 0.0
    day = date(on.year if on.month > 8 else on.year - 1, 11, 1)
    while day <= on:
        t = get(day, "temperature_2m_mean")
        if t is not None:
            if t < 0:
                fdd += -t
                h_ice = math.sqrt(h_ice ** 2 + ICE_A_CM ** 2 * -t)
            else:
                h_ice = max(0.0, h_ice - ICE_B_CM * t)
        day += timedelta(days=1)

    t7 = last("temperature_2m_mean", 7)
    snow7 = last("snowfall_sum", 7)
    t0, sd0 = get(on, "temperature_2m_mean"), get(on, "snow_depth_max_m")
    return {
        "t_mean_d0": round(t0, 2) if t0 is not None else None,
        "t_mean_7d": round(sum(t7) / len(t7), 2) if t7 else None,
        "fdd_accum_since_nov1": round(fdd, 1),
        "fdd_30d": round(sum(-t for t in last("temperature_2m_mean", 30) if t < 0), 1),
        "h_ice_cm": round(h_ice, 1),
        "snowfall_7d": round(sum(snow7), 2) if snow7 else None,
        "snow_depth_d0_m": round(sd0, 3) if sd0 is not None else None,
    }


@functools.lru_cache(maxsize=256)
def cell_predictors(on):
    """(len(FEATURES), n_cells) predictors of every cell on day `on`."""
    series = _series()
    vals = []
    for cid, _, _ in cells():
        if on.isoformat() not in series[cid]:
            raise KeyError(f"cell {cid} has no data for {on}; extend the seasons in fetch_weather.py")
        p = predictors(series[cid], on)
        vals.append([p[k] for k in FEATURES])
    a = np.asarray(vals, dtype=np.float64).T
    if not np.isfinite(a).all():
        raise ValueError(f"missing weather values on {on}")
    return a


def field(on, transform, crs, shape, factor=FACTOR):
    """(len(FEATURES), ceil(H/f), ceil(W/f)) float32 predictors at the centres of the
    coarse cells of a scene grid with the given affine transform, CRS and shape (H, W).

    Linear interpolation between the grid cell centres (projected to the scene CRS);
    the nearest cell is used outside their convex hull.
    """
    H, W = shape
    h, w = -(-H // factor), -(-W // factor)
    to_scene = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    lat = np.array([c[1] for c in cells()])
    lon = np.array([c[2] for c in cells()])
    pts = np.column_stack(to_scene.transform(lon, lat))

    rr, cc = np.mgrid[0:h, 0:w]
    # coarse cell centres in full-resolution pixels; the last row/column may be a partial cell
    pr = np.minimum((rr + 0.5) * factor, H - 0.5)
    pc = np.minimum((cc + 0.5) * factor, W - 0.5)
    x, y = transform * (pc, pr)
    q = np.column_stack([np.ravel(x), np.ravel(y)])

    vals = cell_predictors(on)
    out = np.empty((len(FEATURES), h, w), np.float32)
    for k in range(len(FEATURES)):
        v = LinearNDInterpolator(pts, vals[k])(q)
        outside = ~np.isfinite(v)
        if outside.any():
            v[outside] = NearestNDInterpolator(pts, vals[k])(q[outside])
        out[k] = v.reshape(h, w)
    return out


def coarse_counts(valid, factor=FACTOR):
    """Number of labelled pixels in each coarse cell, (ceil(H/f), ceil(W/f)) uint32."""
    H, W = valid.shape
    h, w = -(-H // factor), -(-W // factor)
    pad = np.zeros((h * factor, w * factor), np.uint32)
    pad[:H, :W] = valid
    return pad.reshape(h, factor, w, factor).sum(axis=(1, 3)).astype(np.uint32)


def window_mean(wfield, wcount, r0, c0, size, factor=FACTOR):
    """(K,) weather vector of the window rows r0:r0+size, cols c0:c0+size.

    Each coarse cell under the window is weighted by its labelled pixels. A window
    with no labelled pixels gets the plain mean of the cells under it.
    """
    ra, rb = max(r0, 0) // factor, (r0 + size - 1) // factor + 1
    ca, cb = max(c0, 0) // factor, (c0 + size - 1) // factor + 1
    f = wfield[:, ra:rb, ca:cb]
    n = wcount[ra:rb, ca:cb].astype(np.float64)
    if f.shape[1] == 0 or f.shape[2] == 0:
        raise ValueError(f"window ({r0}, {c0}, {size}) is outside the weather field {wfield.shape}")
    if n.sum() == 0:
        return f.reshape(len(f), -1).mean(axis=1).astype(np.float32)
    return ((f * n).reshape(len(f), -1).sum(axis=1) / n.sum()).astype(np.float32)


def select(wfield, features):
    """Rows of a cached field (FEATURES order) in the order a model uses."""
    return np.ascontiguousarray(wfield[[FEATURES.index(f) for f in features]])


def scene_date(image):
    """Acquisition date from a Sentinel-1 product name (S1A_IW_GRDH_1SDV_YYYYMMDD...)."""
    s = Path(image).name[17:25]
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
