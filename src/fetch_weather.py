#!/usr/bin/env python3
"""Download the daily weather series of every grid cell in data/weather/grid/cells.json
from the Open-Meteo historical archive (free, no API key).

The repository already contains the series used in the paper, so this is only
needed for new dates. The archive can be revised, so a fresh download may differ
slightly from the shipped files. Existing files are skipped; delete them to refresh.

The cells are the Open-Meteo grid cells (default model selection: ECMWF IFS at
about 9 km, ERA5 / ERA5-Land before 2017) within 0.12 degrees of the river.

    python src/fetch_weather.py
"""

import csv
import json
import sys
import time
from datetime import date

import requests

from config import WEATHER_GRID_DIR

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
TIMEZONE = "America/New_York"
DAILY = ["temperature_2m_mean", "temperature_2m_min", "temperature_2m_max",
         "snowfall_sum", "precipitation_sum"]

# ice season -> (1 November, last acquisition of that season)
SEASONS = {
    "2016_2017": ("2016-11-01", "2017-03-08"), "2017_2018": ("2017-11-01", "2018-04-20"),
    "2018_2019": ("2018-11-01", "2019-03-22"), "2019_2020": ("2019-11-01", "2020-03-21"),
    "2020_2021": ("2020-11-01", "2021-03-28"), "2021_2022": ("2021-11-01", "2022-03-23"),
    "2022_2023": ("2022-11-01", "2023-02-22"), "2023_2024": ("2023-11-01", "2024-02-24"),
    "2024_2025": ("2024-11-01", "2025-03-07"), "2025_2026": ("2025-11-01", "2026-03-26"),
}


def get(params, tries=12):
    for i in range(tries):
        try:
            r = requests.get(ARCHIVE, params=params, timeout=(15, 60))
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code}: {r.text[:200]}", file=sys.stderr, flush=True)
            if r.status_code == 429:
                # rate limited; the hourly and daily limits need a long wait
                time.sleep(3600 if ("Hourly" in r.text or "Daily" in r.text) else 65)
                continue
        except requests.RequestException as e:
            print(f"  request error: {e}", file=sys.stderr, flush=True)
        time.sleep(min(2 ** i, 300))
    raise RuntimeError(f"request failed after {tries} tries: {params}")


def main():
    meta = json.loads((WEATHER_GRID_DIR / "cells.json").read_text())
    out_dir = WEATHER_GRID_DIR / "series"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(c, s) for c in meta["cells"] for s in SEASONS
            if not (out_dir / f"{c['id']}_{s}.csv").exists()]
    print(f"{len(meta['cells'])} cells x {len(SEASONS)} seasons, {len(todo)} files to download")

    for n, (c, season) in enumerate(todo, 1):
        d0, d1 = SEASONS[season]
        j = get({"latitude": c["lat"], "longitude": c["lon"], "start_date": d0, "end_date": d1,
                 "daily": ",".join(DAILY), "hourly": "snow_depth", "timezone": TIMEZONE})
        # the answer must come from this cell, not a neighbouring one
        if abs(j["latitude"] - c["lat"]) > 1e-3 or abs(j["longitude"] - c["lon"]) > 1e-3:
            raise RuntimeError(f"{c['id']} was served by ({j['latitude']}, {j['longitude']})")

        # snow depth is only available hourly; keep the daily maximum
        depth = {}
        for t, v in zip(j["hourly"]["time"], j["hourly"]["snow_depth"]):
            if v is not None:
                depth[t[:10]] = max(depth.get(t[:10], v), v)

        tmp = out_dir / f"{c['id']}_{season}.csv.part"
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date"] + DAILY + ["snow_depth_max_m"])
            for i, day in enumerate(j["daily"]["time"]):
                w.writerow([day] + [j["daily"][v][i] for v in DAILY] + [depth.get(day)])
        tmp.rename(out_dir / f"{c['id']}_{season}.csv")

        days = (date.fromisoformat(d1) - date.fromisoformat(d0)).days + 1
        print(f"  [{n}/{len(todo)}] {c['id']} {season}", flush=True)
        time.sleep(max(1.0, days / 14 * 0.8))   # a request costs about days/14 API calls

    print("done")


if __name__ == "__main__":
    main()
