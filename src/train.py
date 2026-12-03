#!/usr/bin/env python3
"""Train one model on one split.

    python src/train.py --split bsearch --model wxh --seed 42
    python src/train.py --split test2019 --model base --smoke

The best checkpoint (by 3-epoch smoothed validation mIoU) and the per-epoch
history go to outputs/runs/<run-name>/. Evaluate it with src/test.py.
"""

import argparse
import csv
import json
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import RUNS_DIR, SPLITS_DIR, Config, MODELS, OUTPUT_DIR
from dataset import SceneDataset, norm_stats, read_split
from losses import combined_loss, confusion_counts, iou_metrics
from model import RiverIceUnet


def resolve_split(name):
    p = Path(name)
    if p.exists():
        return p.resolve()
    p = SPLITS_DIR / f"{name}.json"
    if p.exists():
        return p
    raise SystemExit(f"split not found: {name}")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def amp_enabled(cfg, device):
    # FP16 is slower than FP32 on GPUs older than Volta
    return (cfg.amp and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] >= 7)


def loader(ds, cfg, train):
    kw = dict(batch_size=cfg.batch_size, shuffle=train, drop_last=train,
              num_workers=cfg.num_workers, pin_memory=True)
    if cfg.num_workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    return DataLoader(ds, **kw)


def run_epoch(model, dl, cfg, device, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    use_amp = amp_enabled(cfg, device)
    loss_sum, n = 0.0, 0
    counts = np.zeros(4)
    for x, w, tgt, valid in dl:
        x, w = x.to(device, non_blocking=True), w.to(device, non_blocking=True)
        tgt, valid = tgt.to(device, non_blocking=True), valid.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(device.type, enabled=use_amp):
            logits = model(x, w)
            loss = combined_loss(logits, tgt, valid, cfg)
        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        counts += confusion_counts(logits.float(), tgt, valid)
        loss_sum += loss.item() * x.size(0)
        n += x.size(0)
    return {"loss": loss_sum / max(n, 1), **iou_metrics(*counts)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, help="split name in splits/ or a path to a split json")
    ap.add_argument("--model", default="base", choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", default=None, help="default: <model>-<split>-s<seed>")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="2 short epochs to check the pipeline")
    ap.add_argument("--mlflow", action="store_true", help="also log params and metrics to MLflow")
    args = ap.parse_args()

    split_path = resolve_split(args.split)
    cfg = Config(model=args.model, seed=args.seed)
    if args.smoke:
        cfg.epochs, cfg.train_patches_per_pair, cfg.batch_size, cfg.num_workers = 2, 4, 4, 2
    if args.epochs:
        cfg.epochs = args.epochs
    run_name = args.run_name or f"{args.model}-{split_path.stem}-s{args.seed}" + ("-smoke" if args.smoke else "")
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits, _ = read_split(split_path)
    norm = norm_stats(splits["train"], cfg.weather_features)
    train_ds = SceneDataset(splits["train"], cfg, norm, train=True)
    val_ds = SceneDataset(splits["val"], cfg, norm, train=False)
    print(f"run {run_name}: model={cfg.model} split={split_path.name} "
          f"train scenes={len(train_ds.images)} val scenes={len(val_ds.images)} "
          f"val patches={len(val_ds)} device={device}")
    train_dl, val_dl = loader(train_ds, cfg, True), loader(val_ds, cfg, False)

    model = RiverIceUnet(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler(enabled=amp_enabled(cfg, device))

    (run_dir / "config.json").write_text(json.dumps(
        {"cfg": cfg.to_dict(), "split": str(split_path), "norm": norm}, indent=2))

    mlflow = None
    if args.mlflow:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{OUTPUT_DIR / 'mlflow.db'}")
        if mlflow.get_experiment_by_name("river-ice") is None:
            mlflow.create_experiment("river-ice", (OUTPUT_DIR / "mlartifacts").as_uri())
        mlflow.set_experiment("river-ice")
        mlflow.start_run(run_name=run_name)
        mlflow.log_params({**cfg.to_dict(), "split": split_path.name})

    ckpt_path = run_dir / "best.pt"
    history = open(run_dir / "history.csv", "w", newline="")
    log = csv.writer(history)
    log.writerow(["epoch", "sec", "lr", "train_loss", "train_miou", "val_loss", "val_miou",
                  "val_ice_iou", "val_water_iou", "val_miou_smooth"])

    # Model selection uses the mean of the last 3 val mIoUs because the small
    # validation set is noisy. Until 3 epochs exist the latest model is kept.
    best, since_best = -1.0, 0
    recent = deque(maxlen=3)
    for epoch in range(cfg.epochs):
        t0 = time.time()
        tr = run_epoch(model, train_dl, cfg, device, optimizer, scaler)
        va = run_epoch(model, val_dl, cfg, device)
        lr = scheduler.get_last_lr()[0]
        scheduler.step()
        recent.append(va["miou"])
        smooth = sum(recent) / len(recent)
        dt = time.time() - t0
        log.writerow([epoch, round(dt, 1), lr, tr["loss"], tr["miou"], va["loss"], va["miou"],
                      va["ice_iou"], va["water_iou"], smooth])
        history.flush()
        if mlflow:
            mlflow.log_metrics({"train_loss": tr["loss"], "train_miou": tr["miou"],
                                "val_loss": va["loss"], "val_miou": va["miou"],
                                "val_miou_smooth": smooth}, step=epoch)
        print(f"ep{epoch:02d} {dt:5.1f}s  train loss {tr['loss']:.3f} mIoU {tr['miou']:.3f} | "
              f"val loss {va['loss']:.3f} mIoU {va['miou']:.3f} (smooth {smooth:.3f})")

        warming = len(recent) < recent.maxlen
        if warming or smooth > best:
            if not warming:
                best = smooth
            since_best = 0
            torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(), "norm": norm,
                        "split": str(split_path), "epoch": epoch, "val_miou": va["miou"],
                        "val_miou_smooth": smooth}, ckpt_path)
        else:
            since_best += 1
            if since_best >= cfg.patience:
                print(f"early stop at epoch {epoch}, best smoothed val mIoU {best:.4f}")
                break

    history.close()
    if best < 0:            # stopped before the smoothing window filled
        best = smooth
    if mlflow:
        mlflow.log_metric("best_val_miou_smooth", best)
        mlflow.end_run()
    print(f"done. best smoothed val mIoU {best:.4f} -> {ckpt_path}")


if __name__ == "__main__":
    main()
