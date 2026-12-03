"""Patch dataset over the cached scenes.

Train: random crops from each scene (rejecting crops with too few labelled
pixels), then augmentation. Val/test: a fixed grid of patches.

Each item is (image, weather, target, valid):
    image   (3, P, P) float32, standardised, NaN replaced by 0
    weather (K,) float32, the standardised weather vector of the patch (K = 0 for the baseline)
    target  (1, P, P) float32, ice = 1
    valid   (1, P, P) float32, 1 where the pixel counts in loss and metrics
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from augment import apply, build_train_aug
from config import CACHE_DIR
from weather import select, window_mean


def read_split(path):
    d = json.loads(Path(path).read_text())
    return d["splits"], d.get("holdout", [])


def cache_path(image):
    return CACHE_DIR / f"{Path(image).stem}.npz"


def cached(images):
    """Keep the scenes that are in the cache, warn about the rest."""
    have = [im for im in images if cache_path(im).exists()]
    for im in images:
        if im not in have:
            print(f"  [missing] {Path(im).stem} is not cached, skipped")
    return have


def load_scene(image, features=()):
    """A cached scene; the weather field keeps only the given predictors, in that order."""
    with np.load(cache_path(image)) as d:
        sc = {"channels": d["channels"], "target": d["target"], "valid": d["valid"]}
        if features:
            sc["wfield"] = select(d["wfield"], features)
            sc["wcount"] = d["wcount"]
    return sc


def norm_stats(train_images, features):
    """Per-channel mean/std over the labelled pixels of the training scenes, and
    mean/std of the weather predictors over the same pixels (each coarse weather
    cell counts once per labelled pixel in it)."""
    s1, s2, cnt = np.zeros(3), np.zeros(3), np.zeros(3)
    k = len(features)
    w1, w2, wn = np.zeros(k), np.zeros(k), 0.0
    train_images = cached(train_images)
    if not train_images:
        raise SystemExit(f"no training scenes in {CACHE_DIR}; run src/prepare_cache.py first")
    for im in train_images:
        sc = load_scene(im, features)
        for c in range(3):
            vals = sc["channels"][c][sc["valid"] & np.isfinite(sc["channels"][c])]
            s1[c] += vals.sum()
            s2[c] += (vals.astype(np.float64) ** 2).sum()
            cnt[c] += vals.size
        if features:
            f = sc["wfield"].astype(np.float64).reshape(k, -1)
            n = sc["wcount"].astype(np.float64).ravel()
            w1 += (f * n).sum(axis=1)
            w2 += (f ** 2 * n).sum(axis=1)
            wn += n.sum()
    mean = s1 / cnt
    std = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 1e-6))
    out = {"mean": mean.tolist(), "std": std.tolist(), "w_mean": [], "w_std": []}
    if features:
        w_mean = w1 / wn
        out["w_mean"] = w_mean.tolist()
        out["w_std"] = np.sqrt(np.maximum(w2 / wn - w_mean ** 2, 1e-6)).tolist()
    return out


def standardise_weather(w, norm):
    if len(w) == 0:
        return np.zeros(0, np.float32)
    return ((w - np.asarray(norm["w_mean"], np.float32))
            / np.asarray(norm["w_std"], np.float32)).astype(np.float32)


class SceneDataset(Dataset):
    def __init__(self, images, cfg, norm, train):
        self.cfg = cfg
        self.train = train
        self.ps = cfg.patch_size
        self.images = cached(images)
        self.scenes = [load_scene(im, cfg.weather_features) for im in self.images]
        self.norm = norm
        self.mean = np.asarray(norm["mean"], np.float32)[:, None, None]
        self.std = np.asarray(norm["std"], np.float32)[:, None, None]
        self.aug = build_train_aug(cfg) if train else None
        self.index = self._build_index()

    def _build_index(self):
        if self.train:
            return [(si, None, None) for si in range(len(self.scenes))
                    for _ in range(self.cfg.train_patches_per_pair)]
        items, ps, stride = [], self.ps, self.cfg.val_stride
        for si, sc in enumerate(self.scenes):
            H, W = sc["valid"].shape
            for r in range(0, max(1, H - ps + 1), stride):
                for c in range(0, max(1, W - ps + 1), stride):
                    r0, c0 = min(r, max(0, H - ps)), min(c, max(0, W - ps))
                    if sc["valid"][r0:r0 + ps, c0:c0 + ps].mean() >= self.cfg.min_valid_frac:
                        items.append((si, r0, c0))
        return items

    def __len__(self):
        return len(self.index)

    def _random_patch(self, sc):
        H, W = sc["valid"].shape
        ps = self.ps
        for _ in range(20):
            r0 = np.random.randint(0, max(1, H - ps + 1))
            c0 = np.random.randint(0, max(1, W - ps + 1))
            if sc["valid"][r0:r0 + ps, c0:c0 + ps].mean() >= self.cfg.min_valid_frac:
                break
        return r0, c0

    def _crop(self, sc, r0, c0):
        ps = self.ps
        ch = sc["channels"][:, r0:r0 + ps, c0:c0 + ps]
        tg = sc["target"][r0:r0 + ps, c0:c0 + ps]
        va = sc["valid"][r0:r0 + ps, c0:c0 + ps]
        if ch.shape[1] != ps or ch.shape[2] != ps:     # scene smaller than a patch
            ph, pw = ps - ch.shape[1], ps - ch.shape[2]
            ch = np.pad(ch, ((0, 0), (0, ph), (0, pw)), constant_values=np.nan)
            tg = np.pad(tg, ((0, ph), (0, pw)))
            va = np.pad(va, ((0, ph), (0, pw)))
        return ch.astype(np.float32), tg.astype(np.float32), va.astype(bool)

    def __getitem__(self, i):
        si, r0, c0 = self.index[i]
        sc = self.scenes[si]
        if self.train:
            r0, c0 = self._random_patch(sc)
        ch, tg, va = self._crop(sc, r0, c0)
        # the weather vector belongs to where the patch was cut, so take it before augmenting
        w = np.zeros(0, np.float32)
        if self.cfg.weather_features:
            w = standardise_weather(window_mean(sc["wfield"], sc["wcount"], r0, c0, self.ps), self.norm)
        if self.train:
            ch, tg, va = apply(self.aug, ch, tg, va)

        ch = (ch - self.mean) / self.std
        va = va & np.isfinite(ch).all(axis=0)
        ch = np.nan_to_num(ch, nan=0.0, posinf=0.0, neginf=0.0)
        tg = np.where(va, tg, 0.0)
        return (torch.from_numpy(ch.astype(np.float32)),
                torch.from_numpy(w),
                torch.from_numpy(tg.astype(np.float32))[None],
                torch.from_numpy(va.astype(np.float32))[None])
