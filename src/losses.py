"""BCE + soft Dice on labelled pixels only, and IoU metrics from pixel counts."""

import torch
import torch.nn.functional as F


def masked_bce(logits, target, valid):
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid
    return loss.sum() / valid.sum().clamp_min(1.0)


def masked_dice(logits, target, valid, eps=1e-6):
    p = torch.sigmoid(logits) * valid
    t = target * valid
    inter = (p * t).sum((0, 2, 3))
    card = p.sum((0, 2, 3)) + t.sum((0, 2, 3))
    return 1.0 - ((2 * inter + eps) / (card + eps)).mean()


def combined_loss(logits, target, valid, cfg):
    bce = masked_bce(logits, target, valid)
    dice = masked_dice(logits, target, valid)
    return cfg.bce_weight * bce + cfg.dice_weight * dice


@torch.no_grad()
def confusion_counts(logits, target, valid, thr=0.5):
    """(tp, fp, fn, tn) over labelled pixels, ice = positive."""
    pred = (torch.sigmoid(logits) > thr).float() * valid
    tgt = target * valid
    tp = (pred * tgt).sum().item()
    fp = (pred * (1 - tgt) * valid).sum().item()
    fn = ((1 - pred) * tgt * valid).sum().item()
    tn = ((1 - pred) * (1 - tgt) * valid).sum().item()
    return tp, fp, fn, tn


def iou_metrics(tp, fp, fn, tn, eps=1e-9):
    ice = tp / (tp + fp + fn + eps)
    water = tn / (tn + fp + fn + eps)
    n = tp + fp + fn + tn
    return {"miou": 0.5 * (ice + water), "ice_iou": ice, "water_iou": water,
            "f1": 2 * tp / (2 * tp + fp + fn + eps),
            "precision": tp / (tp + fp + eps), "recall": tp / (tp + fn + eps),
            "acc": (tp + tn) / (n + eps), "n_px": int(n),
            "true_ice_frac": (tp + fn) / (n + eps), "pred_ice_frac": (tp + fp) / (n + eps)}
