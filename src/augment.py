"""Training augmentation, applied jointly to the image, target and valid mask.

Geometric: flips, 90 degree rotations, a small free rotation and zoom. Pixels
rotated in from outside the patch become invalid and are ignored by the loss.
Radiometric (on the dB channels, before normalisation): a per-patch gain and
contrast change and additive dB noise, which is multiplicative speckle in
linear power.
"""

import albumentations as A
import cv2
import numpy as np


class SpeckleDB(A.ImageOnlyTransform):
    def __init__(self, sigma_db=1.0, p=0.5):
        super().__init__(p=p)
        self.sigma_db = float(sigma_db)

    def apply(self, img, **params):
        return img + np.random.normal(0.0, self.sigma_db, img.shape).astype(np.float32)

    def get_transform_init_args_names(self):
        return ("sigma_db",)


class RadiometricDB(A.ImageOnlyTransform):
    """out = mean + scale * (x - mean) + offset on co- and cross-pol. The co - cross
    channel is recomputed afterwards so it stays consistent."""

    def __init__(self, gain_db=1.5, contrast=0.1, p=0.5):
        super().__init__(p=p)
        self.gain_db = float(gain_db)
        self.contrast = float(contrast)

    def apply(self, img, **params):
        out = img.copy()
        offset = np.random.uniform(-self.gain_db, self.gain_db) if self.gain_db > 0 else 0.0
        scale = 1.0 + (np.random.uniform(-self.contrast, self.contrast) if self.contrast > 0 else 0.0)
        for c in (0, 1):
            ch = out[..., c]
            finite = np.isfinite(ch)
            m = float(ch[finite].mean()) if finite.any() else 0.0
            out[..., c] = m + scale * (ch - m) + offset
        out[..., 2] = out[..., 0] - out[..., 1]
        return out

    def get_transform_init_args_names(self):
        return ("gain_db", "contrast")


def build_train_aug(cfg):
    tfs = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Rotate(limit=cfg.free_angle, p=0.5, interpolation=cv2.INTER_LINEAR,
                 border_mode=cv2.BORDER_CONSTANT, fill=0.0,
                 mask_interpolation=cv2.INTER_NEAREST, fill_mask=0),
    ]
    if cfg.scale_limit > 0:
        tfs.append(A.Affine(scale=(1.0 - cfg.scale_limit, 1.0 + cfg.scale_limit), p=0.5,
                            keep_ratio=True, interpolation=cv2.INTER_LINEAR,
                            mask_interpolation=cv2.INTER_NEAREST,
                            border_mode=cv2.BORDER_CONSTANT, fill=0.0, fill_mask=0))
    if cfg.radio_gain_db > 0 or cfg.radio_contrast > 0:
        tfs.append(RadiometricDB(cfg.radio_gain_db, cfg.radio_contrast, p=0.5))
    if cfg.speckle_db > 0:
        tfs.append(SpeckleDB(cfg.speckle_db, p=0.5))
    return A.Compose(tfs, additional_targets={"valid": "mask"})


def apply(aug, image_chw, target_hw, valid_hw):
    out = aug(image=np.transpose(image_chw, (1, 2, 0)),
              mask=target_hw.astype(np.float32),
              valid=valid_hw.astype(np.uint8))
    return (np.transpose(out["image"], (2, 0, 1)).astype(np.float32),
            out["mask"].astype(np.float32),
            out["valid"].astype(bool))
