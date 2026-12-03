#!/usr/bin/env python3
"""Leakage-safe train / val / test split of the image-mask pairs.

Scenes a few days apart are near duplicates (the ice barely changes), so pairs
are clustered by acquisition date (single linkage within --buffer-days) and each
cluster goes to one split as a whole.

Hard constraints for every split:
  - all three Sentinel-2 tiles (T18TVQ, T18TWQ, T18TWR) are present
  - at least --min-class-frac of the labelled pixels are water and at least as much ice

A seeded random search over cluster assignments keeps the feasible assignment
whose split sizes, ice fractions and per-tile shares are closest to the targets.
Scenes listed in splits/holdout.txt are kept out of every split.

    python src/split.py --val 0.15 --test 0.15 --n-iter 2000000 --seed 42 --out splits/bsearch.json
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from config import HOLDOUT_TXT, PAIRS_JSON, ROOT

TILES = ("T18TVQ", "T18TWQ", "T18TWR")


def load_holdout(path):
    p = Path(path)
    if not p.exists():
        return set()
    return {ln.strip() for ln in p.read_text().splitlines()
            if ln.strip() and not ln.startswith("#")}


def source_name():
    try:
        return str(PAIRS_JSON.relative_to(ROOT))
    except ValueError:
        return str(PAIRS_JSON)


def load_pairs(pol):
    pairs = json.loads(PAIRS_JSON.read_text())["pairs"]
    if pol != "all":
        pairs = [p for p in pairs if pol in p["image"]]
    return sorted(pairs, key=lambda p: (p["image_date"], p["image"]))


def cluster_by_date(pairs, buffer_days):
    clusters, cur, last = [], [], None
    for p in sorted(pairs, key=lambda p: p["image_date"]):
        d = date.fromisoformat(p["image_date"])
        if last is None or (d - last).days <= buffer_days:
            cur.append(p)
        else:
            clusters.append(cur)
            cur = [p]
        last = d
    if cur:
        clusters.append(cur)
    return clusters


def cluster_stats(cluster):
    tile_counts = Counter(t for p in cluster for t in p["tiles"].split(","))
    return {"n_pairs": len(cluster),
            "water": sum(p["merged_class0"] for p in cluster),
            "ice": sum(p["merged_class1"] for p in cluster),
            "tiles": set(tile_counts),
            "tile_counts": tile_counts}


def evaluate(assignment, cstats, ratios, min_class_frac, tile_totals, region_weight):
    """(feasible, score); lower score is better."""
    agg = {s: {"n_pairs": 0, "water": 0, "ice": 0, "tiles": set(), "tile_counts": Counter()}
           for s in ratios}
    for ci, s in enumerate(assignment):
        st, a = cstats[ci], agg[s]
        a["n_pairs"] += st["n_pairs"]
        a["water"] += st["water"]
        a["ice"] += st["ice"]
        a["tiles"] |= st["tiles"]
        a["tile_counts"].update(st["tile_counts"])

    for a in agg.values():
        labelled = a["water"] + a["ice"]
        if a["n_pairs"] == 0 or labelled == 0 or not set(TILES) <= a["tiles"]:
            return False, None
        if min(a["ice"], a["water"]) / labelled < min_class_frac:
            return False, None

    total_pairs = sum(a["n_pairs"] for a in agg.values())
    global_ice = sum(a["ice"] for a in agg.values()) / sum(a["water"] + a["ice"] for a in agg.values())
    score = 0.0
    for s, a in agg.items():
        score += (a["n_pairs"] / total_pairs - ratios[s]) ** 2
        score += 0.5 * (a["ice"] / (a["water"] + a["ice"]) - global_ice) ** 2
        for t, total in tile_totals.items():
            if total:
                score += region_weight * (a["tile_counts"].get(t, 0) / total - ratios[s]) ** 2
    return True, score


def search(cstats, ratios, min_class_frac, n_iter, seed, tile_totals, region_weight):
    rng = random.Random(seed)
    names = list(ratios)
    weights = [ratios[n] for n in names]
    best, best_score, n_feasible = None, None, 0
    for _ in range(n_iter):
        assignment = rng.choices(names, weights=weights, k=len(cstats))
        ok, score = evaluate(assignment, cstats, ratios, min_class_frac, tile_totals, region_weight)
        if not ok:
            continue
        n_feasible += 1
        if best_score is None or score < best_score:
            best, best_score = list(assignment), score
    return best, best_score, n_feasible


def split_summary(plist):
    water = sum(p["merged_class0"] for p in plist)
    ice = sum(p["merged_class1"] for p in plist)
    tile_pairs = Counter(t for p in plist for t in p["tiles"].split(","))
    return {"n_pairs": len(plist), "water_px": water, "ice_px": ice,
            "ice_frac": round(ice / (water + ice), 4) if water + ice else 0.0,
            "tiles": sorted(tile_pairs),
            "tile_pairs": {t: tile_pairs[t] for t in sorted(tile_pairs)},
            "dates": sorted({p["image_date"] for p in plist})}


def build_output(assignment, clusters, params):
    splits = defaultdict(list)
    for ci, s in enumerate(assignment):
        splits[s] += clusters[ci]
    out = {"params": params, "splits": {}, "summary": {}}
    for s in params["ratios"]:
        out["splits"][s] = sorted(p["image"] for p in splits.get(s, []))
        out["summary"][s] = split_summary(splits.get(s, []))
    return out


def min_gap_days(out):
    """Smallest gap in days between two scenes in different splits."""
    rows = sorted((date.fromisoformat(d), s) for s in out["summary"]
                  for d in out["summary"][s]["dates"])
    gaps = [abs((b[0] - a[0]).days) for i, a in enumerate(rows) for b in rows[i + 1:] if a[1] != b[1]]
    return min(gaps) if gaps else None


def print_summary(out):
    print(f"\n{'split':<7}{'pairs':>6}{'water_px':>14}{'ice_px':>14}{'ice_frac':>10}  tile pairs")
    for s, d in out["summary"].items():
        tiles = " ".join(f"{t[3:]}={d['tile_pairs'].get(t, 0)}" for t in TILES)
        print(f"{s:<7}{d['n_pairs']:>6}{d['water_px']:>14,}{d['ice_px']:>14,}{d['ice_frac']:>10}  {tiles}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pol", choices=["1SDV", "1SDH", "all"], default="1SDV")
    ap.add_argument("--buffer-days", type=int, default=4)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--min-class-frac", type=float, default=0.12)
    ap.add_argument("--region-weight", type=float, default=1.0)
    ap.add_argument("--n-iter", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout-file", default=str(HOLDOUT_TXT))
    args = ap.parse_args()

    ratios = {"train": round(1 - args.val - args.test, 4), "val": args.val}
    if args.test > 0:
        ratios["test"] = args.test

    holdout = load_holdout(args.holdout_file)
    pairs = load_pairs(args.pol)
    held = [p for p in pairs if p["image"] in holdout]
    pairs = [p for p in pairs if p["image"] not in holdout]
    clusters = cluster_by_date(pairs, args.buffer_days)
    cstats = [cluster_stats(c) for c in clusters]
    tile_totals = Counter()
    for st in cstats:
        tile_totals.update(st["tile_counts"])
    print(f"{len(pairs)} pairs ({len(held)} held out), {len(clusters)} date clusters, ratios {ratios}")

    best, score, n_feasible = search(cstats, ratios, args.min_class_frac, args.n_iter,
                                     args.seed, tile_totals, args.region_weight)
    if best is None:
        raise SystemExit("no feasible split; relax --min-class-frac or --buffer-days")
    print(f"feasible assignments: {n_feasible}, best score {score:.5f}")

    params = {"pol": args.pol, "buffer_days": args.buffer_days, "ratios": ratios,
              "min_class_frac": args.min_class_frac, "region_weight": args.region_weight,
              "seed": args.seed, "n_iter": args.n_iter, "n_pairs": len(pairs),
              "n_clusters": len(clusters), "n_holdout": len(held),
              "source_report": source_name()}
    out = build_output(best, clusters, params)
    out["params"]["cross_split_min_date_gap_days"] = min_gap_days(out)
    out["holdout"] = sorted(p["image"] for p in held)

    print_summary(out)
    print(f"min gap between splits: {out['params']['cross_split_min_date_gap_days']} days")
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
