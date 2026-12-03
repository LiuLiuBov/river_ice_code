"""Paths and hyperparameters shared by all scripts."""

import os
from dataclasses import dataclass, asdict, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("RIVERICE_DATA") or ROOT / "data")
IMAGES_DIR = DATA_DIR / "images"
MASKS_DIR = DATA_DIR / "masks"
PAIRS_JSON = DATA_DIR / "pairs.json"
WEATHER_GRID_DIR = DATA_DIR / "weather" / "grid"

SPLITS_DIR = ROOT / "splits"
HOLDOUT_TXT = SPLITS_DIR / "holdout.txt"

OUTPUT_DIR = Path(os.environ.get("RIVERICE_OUTPUT") or ROOT / "outputs")
CACHE_DIR = OUTPUT_DIR / "cache"
RUNS_DIR = OUTPUT_DIR / "runs"
RESULTS_DIR = OUTPUT_DIR / "test_results"

# Model variants. All use the same 3 SAR channels; the weather variants add a
# weather vector per window that modulates the encoder bottleneck (FiLM).
# The third predictor is what differs: season FDD, 30-day FDD or the ice-thickness proxy.
MODELS = {
    "base": (),
    "wx": ("t_mean_d0", "t_mean_7d", "fdd_accum_since_nov1", "snowfall_7d", "snow_depth_d0_m"),
    "wx30": ("t_mean_d0", "t_mean_7d", "fdd_30d", "snowfall_7d", "snow_depth_d0_m"),
    "wxh": ("t_mean_d0", "t_mean_7d", "h_ice_cm", "snowfall_7d", "snow_depth_d0_m"),
}


@dataclass
class Config:
    model: str = "base"
    weather_features: tuple = ()

    # inputs: [co-pol dB, cross-pol dB, co - cross dB]
    calibration: str = "Gamma0"         # Beta0 | Gamma0 | Sigma0
    in_channels: int = 3
    fill_dots_max_px: int = 32          # fill tiny unlabelled specks in the masks

    # patches
    patch_size: int = 320
    train_patches_per_pair: int = 40    # random crops per scene per epoch
    min_valid_frac: float = 0.20        # skip patches with fewer labelled pixels
    val_stride: int = 192

    # augmentation
    free_angle: float = 20.0
    scale_limit: float = 0.058245828039608386
    speckle_db: float = 1.223705789444759
    radio_gain_db: float = 0.4184815819561255
    radio_contrast: float = 0.08764339456056544

    # network
    encoder: str = "resnet18"
    encoder_weights: str = "imagenet"
    dropout: float = 0.05454749016213018
    weather_film_dropout: float = 0.3

    # optimisation
    epochs: int = 100
    patience: int = 10
    batch_size: int = 32
    lr: float = 0.0003574712922600243
    weight_decay: float = 0.0022648248189516837
    dice_weight: float = 1.5979909127171077
    bce_weight: float = 1.397987726295555
    amp: bool = True
    seed: int = 42
    num_workers: int = field(default_factory=lambda: int(os.environ.get("RIVERICE_WORKERS", "6")))

    def __post_init__(self):
        if self.model not in MODELS:
            raise ValueError(f"unknown model {self.model!r}, expected one of {list(MODELS)}")
        self.weather_features = tuple(self.weather_features or MODELS[self.model])

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "weather_features" in known:
            known["weather_features"] = tuple(known["weather_features"])
        return cls(**known)
