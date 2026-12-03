#!/usr/bin/env python3
"""Leave-one-year-out split: every pair acquired in --year is the test set, the
remaining pairs are split into train / val with the same search as split.py.

    python src/make_year_split.py --year 2019 --out splits/test2019.json

Pairs within --buffer-days of a test scene are dropped from train / val.
"""

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

from config import HOLDOUT_TXT
from split import (build_output, cluster_by_date, cluster_stats, load_holdout, load_pairs,
                   min_gap_days, print_summary, search, source_name, split_summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pol", choices=["1SDV", "1SDH", "all"], default="1SDV")
    ap.add_argument("--buffer-days", type=int, default=4)
    ap.add_argument("--val", type=float, default=0.15, help="val fraction of the non-test pairs")
    ap.add_argument("--min-class-frac", type=float, default=0.12)
    ap.add_argument("--region-weight", type=float, default=1.0)
    ap.add_argument("--n-iter", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--holdout-file", default=str(HOLDOUT_TXT))
    args = ap.parse_args()

    holdout = load_holdout(args.holdout_file)
    pairs = load_pairs(args.pol)
    held = [p for p in pairs if p["image"] in holdout]
    pairs = [p for p in pairs if p["image"] not in holdout]

    test = [p for p in pairs if date.fromisoformat(p["image_date"]).year == args.year]
    if not test:
        raise SystemExit(f"no pairs acquired in {args.year}")
    test_dates = [date.fromisoformat(p["image_date"]) for p in test]
    pool = [p for p in pairs if p not in test]
    near = [p for p in pool if min(abs((date.fromisoformat(p["image_date"]) - t).days)
                                   for t in test_dates) <= args.buffer_days]
    pool = [p for p in pool if p not in near]
    if near:
        print(f"dropped {len(near)} pairs within {args.buffer_days} days of a test scene")

    ratios = {"train": round(1 - args.val, 4), "val": args.val}
    clusters = cluster_by_date(pool, args.buffer_days)
    cstats = [cluster_stats(c) for c in clusters]
    tile_totals = Counter()
    for st in cstats:
        tile_totals.update(st["tile_counts"])
    print(f"test {args.year}: {len(test)} pairs, train/val pool: {len(pool)} pairs "
          f"in {len(clusters)} clusters")

    best, score, n_feasible = search(cstats, ratios, args.min_class_frac, args.n_iter,
                                     args.seed, tile_totals, args.region_weight)
    if best is None:
        raise SystemExit("no feasible train/val split; relax --min-class-frac")
    print(f"feasible assignments: {n_feasible}, best score {score:.5f}")

    params = {"pol": args.pol, "buffer_days": args.buffer_days, "ratios": ratios,
              "min_class_frac": args.min_class_frac, "region_weight": args.region_weight,
              "seed": args.seed, "n_iter": args.n_iter, "n_pairs": len(pool) + len(test),
              "n_clusters": len(clusters), "n_holdout": len(held), "test_year": args.year,
              "n_dropped_near_test": len(near), "source_report": source_name()}
    out = build_output(best, clusters, params)
    out["splits"]["test"] = sorted(p["image"] for p in test)
    out["summary"]["test"] = split_summary(test)
    out["params"]["ratios"]["test"] = round(len(test) / (len(pool) + len(test)), 4)
    out["params"]["cross_split_min_date_gap_days"] = min_gap_days(out)
    out["holdout"] = sorted(p["image"] for p in held)

    print_summary(out)
    print(f"min gap between splits: {out['params']['cross_split_min_date_gap_days']} days")
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
