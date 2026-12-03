#!/usr/bin/env python3
"""Evaluate trained models on whole scenes with sliding-window inference.

    python src/test.py --run wxh-bsearch-s42
    python src/test.py --run wxh-bsearch-s42,wxh-bsearch-s1,wxh-bsearch-s2 --out outputs/test_results/wxh-bsearch-ens

Several comma-separated runs are evaluated as an ensemble (mean probability).
The split comes from the checkpoint unless --split is given. Metrics are
pooled over all pixels of the split (micro average) and also reported per scene.

Writes report.json, report.md, a confusion matrix, a per-scene IoU chart and one
figure per scene to --out (default outputs/test_results/<run>).
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap

from config import RESULTS_DIR, RUNS_DIR
from data_utils import fill_small_invalid
from dataset import load_scene, norm_stats, read_split, cached, standardise_weather
from losses import iou_metrics
from model import load_checkpoint
from train import amp_enabled, resolve_split
from weather import window_mean


@torch.no_grad()
def predict_scene(model, channels, scene, norm, cfg, device, stride=None, tile_batch=8):
    """Ice probability for a whole scene. Overlapping tiles are averaged.

    Each tile gets the weather vector of its own window, as in training.
    """
    C, H, W = channels.shape
    ps = cfg.patch_size
    stride = stride or ps // 2
    mean = np.asarray(norm["mean"], np.float32)[:, None, None]
    std = np.asarray(norm["std"], np.float32)[:, None, None]
    x = np.nan_to_num((channels - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    Hp, Wp = max(H, ps), max(W, ps)
    if (Hp, Wp) != (H, W):
        x = np.pad(x, ((0, 0), (0, Hp - H), (0, Wp - W)))
    prob = np.zeros((Hp, Wp), np.float32)
    cnt = np.zeros((Hp, Wp), np.float32)
    rows = sorted(set(range(0, Hp - ps + 1, stride)) | {Hp - ps})
    cols = sorted(set(range(0, Wp - ps + 1, stride)) | {Wp - ps})
    coords = [(r, c) for r in rows for c in cols]
    use_amp = amp_enabled(cfg, device)
    for k in range(0, len(coords), tile_batch):
        batch = coords[k:k + tile_batch]
        xb = torch.from_numpy(np.stack([x[:, r:r + ps, c:c + ps] for r, c in batch])).to(device)
        if cfg.weather_features:
            w = np.stack([standardise_weather(window_mean(scene["wfield"], scene["wcount"], r, c, ps), norm)
                          for r, c in batch])
        else:
            w = np.zeros((len(batch), 0), np.float32)
        with torch.autocast(device.type, enabled=use_amp):
            logit = model(xb, torch.from_numpy(w).to(device))
        p = torch.sigmoid(logit)[:, 0].float().cpu().numpy()
        for (r, c), pp in zip(batch, p):
            prob[r:r + ps, c:c + ps] += pp
            cnt[r:r + ps, c:c + ps] += 1.0
    return (prob / np.maximum(cnt, 1.0))[:H, :W]


def confusion(prob, target, valid, thr):
    p = (prob > thr) & valid
    t = (target > 0.5) & valid
    return (float(np.count_nonzero(p & t)), float(np.count_nonzero(p & ~t)),
            float(np.count_nonzero(~p & t & valid)), float(np.count_nonzero(~p & ~t & valid)))


# ---- figures ----------------------------------------------------------------

CLS = ListedColormap(["#1f77b4", "#f0f0f0"])
CLS_NORM = BoundaryNorm([-0.5, 0.5, 1.5], CLS.N)
ERR = ListedColormap(["#1f77b4", "#f0f0f0", "#d62728", "#ff7f0e"])
ERR_NORM = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], ERR.N)


def _db(ax, db, title):
    f = db[np.isfinite(db)]
    lo, hi = np.percentile(f, [2, 98]) if f.size else (-30.0, 0.0)
    ax.imshow(db, cmap="gray", vmin=lo, vmax=hi)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def _cls(ax, cls, valid, title):
    ax.imshow(np.ma.masked_where(~valid, cls), cmap=CLS, norm=CLS_NORM, interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def scene_figure(path, channels, target, valid, prob, name, m, thr, max_side=2400):
    step = max(1, int(np.ceil(max(valid.shape) / max_side)))
    s = (slice(None, None, step), slice(None, None, step))
    va, tg, pb = valid[s], target[s], prob[s]
    pred = pb > thr
    t = tg > 0.5
    err = np.zeros(va.shape, np.uint8)
    err[va & ~t & ~pred], err[va & t & pred] = 1, 2
    err[va & ~t & pred], err[va & t & ~pred] = 3, 4

    fig, ax = plt.subplots(2, 3, figsize=(21, 9), constrained_layout=True)
    _db(ax[0, 0], np.where(valid, channels[0], np.nan)[s], "co-pol (dB)")
    _db(ax[0, 1], np.where(valid, channels[1], np.nan)[s], "cross-pol (dB)")
    im = ax[0, 2].imshow(np.ma.masked_where(~va, pb), cmap="magma", vmin=0, vmax=1)
    ax[0, 2].set_title("ice probability", fontsize=10)
    ax[0, 2].axis("off")
    fig.colorbar(im, ax=ax[0, 2], fraction=0.046)
    _cls(ax[1, 0], tg, va, "reference (ice white, water blue, unlabelled grey)")
    _cls(ax[1, 1], pred.astype(np.float32), va, f"prediction (thr {thr:g})")
    ax[1, 2].imshow(np.ma.masked_where(err == 0, err), cmap=ERR, norm=ERR_NORM,
                    interpolation="nearest")
    ax[1, 2].set_title("errors: red = false ice, orange = missed ice", fontsize=10)
    ax[1, 2].axis("off")
    fig.suptitle(f"{name}\nmIoU {m['miou']:.3f} | ice IoU {m['ice_iou']:.3f} | "
                 f"water IoU {m['water_iou']:.3f}", fontsize=12)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def confusion_figure(path, tp, fp, fn, tn, title):
    cm = np.array([[tn, fp], [fn, tp]])
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    fig, ax = plt.subplots(figsize=(5.5, 5), constrained_layout=True)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1], ["water", "ice"])
    ax.set_yticks([0, 1], ["water", "ice"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("reference")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(cm[i, j]):,}\n{cmn[i, j] * 100:.1f}%", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(title, fontsize=9)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def per_scene_figure(path, rows, title):
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(max(8, len(rows) * 1.4), 5), constrained_layout=True)
    for off, key, color in ((-0.27, "ice_iou", "#f0a0a0"), (0, "water_iou", "#1f77b4"),
                            (0.27, "miou", "#2ca02c")):
        ax.bar(x + off, [r[key] for r in rows], 0.27, label=key, color=color)
    ax.set_xticks(x, [r["scene"][17:32] for r in rows], rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("IoU")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(title)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_markdown(path, report):
    g = report["global"]
    lines = ["# Test report", "", f"- runs: {', '.join(report['runs'])}",
             f"- split: {report['split']} ({report['subset']}), {report['n_scenes']} scenes",
             "", "| metric | value |", "|---|---|"]
    lines += [f"| {k} | {g[k]:.4f} |" for k in ("miou", "ice_iou", "water_iou", "f1",
                                                 "precision", "recall", "acc")]
    lines += ["", "| scene | mIoU | ice IoU | water IoU | true ice | pred ice | pixels |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['scene']} | {r['miou']:.4f} | {r['ice_iou']:.4f} | {r['water_iou']:.4f} | "
              f"{r['true_ice_frac']:.3f} | {r['pred_ice_frac']:.3f} | {r['n_px']} |"
              for r in report["per_scene"]]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True,
                    help="run name(s) in outputs/runs or .pt paths, comma-separated")
    ap.add_argument("--split", default=None, help="override the split stored in the checkpoint")
    ap.add_argument("--subset", default="test", help="test | val | train | holdout")
    ap.add_argument("--out", default=None)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--stride", type=int, default=None, help="default: patch_size // 2")
    ap.add_argument("--tile-batch", type=int, default=8)
    ap.add_argument("--fill-holes-max-px", type=int, default=4096,
                    help="score small enclosed unlabelled holes with the nearest label (0 = off)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = args.run.split(",")
    members = []
    for r in runs:
        path = Path(r) if r.endswith(".pt") else RUNS_DIR / r / "best.pt"
        if not path.exists():
            raise SystemExit(f"no checkpoint: {path}")
        members.append(load_checkpoint(path, device))
    cfg = members[0][1]

    split_path = resolve_split(args.split or members[0][2]["split"])
    splits, holdout = read_split(split_path)
    subsets = {**splits, "holdout": holdout}
    if args.subset not in subsets:
        raise SystemExit(f"subset {args.subset!r} not in {split_path.name}")
    images = cached(subsets[args.subset])

    # weather and normalisation are per model; checkpoints without stored stats get
    # them recomputed from the training scenes of the split
    inputs = []
    for model, mcfg, ckpt in members:
        norm = ckpt.get("norm") or norm_stats(splits["train"], mcfg.weather_features)
        inputs.append((model, mcfg, norm))

    first = Path(runs[0]).stem if runs[0].endswith(".pt") else runs[0]
    if args.out:
        out = Path(args.out)
    elif len(runs) == 1:
        out = RESULTS_DIR / first
    else:
        out = RESULTS_DIR / f"{first}-ens{len(runs)}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(runs)} model(s), {split_path.name}/{args.subset}: {len(images)} scenes, "
          f"device={device} -> {out}")

    total = np.zeros(4)
    rows = []
    for i, img in enumerate(images):
        # ensemble = mean of the members' probabilities
        prob = 0.0
        for model, mcfg, norm in inputs:
            sc = load_scene(img, mcfg.weather_features)
            prob = prob + predict_scene(model, sc["channels"], sc, norm, mcfg, device,
                                        args.stride, args.tile_batch)
        prob = prob / len(inputs)
        ch, target = sc["channels"], sc["target"].astype(np.float32)
        valid = sc["valid"].astype(bool)
        if args.fill_holes_max_px > 0:
            target, valid = fill_small_invalid(target, valid, args.fill_holes_max_px)

        c = confusion(prob, target, valid, args.thr)
        total += c
        m = {"scene": Path(img).stem, **iou_metrics(*c)}
        rows.append(m)
        print(f"  [{i + 1}/{len(images)}] {m['scene'][:48]}  mIoU {m['miou']:.3f}  "
              f"ice {m['ice_iou']:.3f}  water {m['water_iou']:.3f}")
        if not args.no_figures:
            scene_figure(out / f"scene_{i:02d}_{m['scene'][:40]}.png", ch, target, valid, prob,
                         m["scene"], m, args.thr)

    g = iou_metrics(*total)
    report = {"runs": runs, "split": split_path.name, "subset": args.subset,
              "n_scenes": len(images), "threshold": args.thr,
              "stride": args.stride or cfg.patch_size // 2,
              "fill_holes_max_px": args.fill_holes_max_px, "global": g, "per_scene": rows}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    write_markdown(out / "report.md", report)
    if not args.no_figures and rows:
        name = ", ".join(runs) if len(runs) < 3 else f"{runs[0]} (+{len(runs) - 1})"
        confusion_figure(out / "confusion.png", *total,
                         title=f"{name} | {args.subset} mIoU {g['miou']:.3f}")
        per_scene_figure(out / "per_scene_iou.png", rows, f"{name} | {args.subset}")
    print(f"\nmIoU {g['miou']:.4f}  ice IoU {g['ice_iou']:.4f}  water IoU {g['water_iou']:.4f}  "
          f"F1 {g['f1']:.4f}  -> {out}")


if __name__ == "__main__":
    main()
