# River ice segmentation on the St. Lawrence River from Sentinel-1 SAR

This is the code for the paper *River Ice Segmentation on the St. Lawrence River
from Sentinel-1 SAR* (Poliakova, Scott and Sudom). It trains a U-Net to label each
pixel of a Sentinel-1 scene as ice or open water, and evaluates it on whole scenes.

There are four models. All of them see the same three SAR channels. Three of them
also get a short weather vector (temperature, snow and a measure of how cold the
season has been), which rescales the deepest encoder features (FiLM).

| `--model` | weather vector |
|-----------|----------------|
| `base` | none, SAR only |
| `wx`   | daily mean temperature, 7-day mean temperature, freezing degree-days since 1 November, 7-day snowfall, snow depth |
| `wx30` | as `wx`, with freezing degree-days over the last 30 days |
| `wxh`  | as `wx`, with a degree-day ice-thickness estimate |

## What's in here

```
data/
  images/                 Sentinel-1 scenes (.tif), not included, see "Data"
  masks/                  ice/water reference masks (.tif), not included
  pairs.json              which masks go with which image
  weather/grid/           daily weather of every Open-Meteo grid cell near the river
splits/
  bsearch.json            the searched train/val/test split ("best split" in the paper)
  test2019.json           all 2019 scenes as the test set
  test2020.json           all 2020 scenes as the test set
  holdout.txt             scenes left out of every split
src/
  prepare_cache.py        aligns every scene with its masks once     -> outputs/cache/
  train.py                trains one model on one split               -> outputs/runs/<run>/
  test.py                 whole-scene evaluation, single or ensemble  -> outputs/test_results/<run>/
  pair_data.py            pairs images with masks                     -> data/pairs.json
  split.py                searched split                              -> splits/*.json
  make_year_split.py      leave-one-year-out split                    -> splits/*.json
  fetch_weather.py        downloads the weather series                -> data/weather/grid/series/
  config.py               paths and hyperparameters
  data_utils.py, dataset.py, augment.py, model.py, losses.py, weather.py
run_experiments.sh        every model x split x seed, plus the ensembles
```

The scripts create `outputs/` on their own.

## Setup

You need Python 3.11 and an NVIDIA GPU. We trained on a TITAN X (Pascal, 12 GB).
One run used about 9 GB of GPU memory and up to about 40 GB of RAM, because all
training scenes are kept in memory.

```bash
conda create -n riverice python=3.11
conda activate riverice
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The first run downloads the ImageNet weights of the encoder, so it needs internet
access once.

## Data

The images and masks are not part of this repository. They are on Zenodo:
https://doi.org/10.5281/zenodo.24804495 (this link always opens the newest version; version 1.0 holds the 12 test scenes of
the best split; the full set of 74 scenes used in the paper follows as a new version). Unzip
`images.zip` and `masks.zip` into `data/`, so the files land in `data/images` and
`data/masks`. Subfolders are fine, files are found by name.

- **Images**: Sentinel-1 IW GRD (1SDV), calibrated and terrain-corrected in SNAP,
  EPSG:32618, 10 m pixels. Two float32 bands of linear Gamma0: band 1 = VV,
  band 2 = VH, NaN where there is no data. The file names keep the Sentinel-1
  product name, because the date is read from it.
- **Masks**: single-band uint8 GeoTIFFs in EPSG:32618 with 0 = water, 1 = ice,
  2 = other, 255 = no data. Sentinel-2 masks carry the date and the MGRS tile in
  the name (`..._20170218T160351_..._T18TWQ_...`); Landsat masks keep the Landsat
  product name.

The weather is already in `data/weather/grid/`, so nothing has to be downloaded
for it. `cells.json` lists the grid cells and `series/` has one file per cell and
ice season. These are the series used for the paper. Open-Meteo sometimes revises
its archive, so a new download (`python src/fetch_weather.py`) can differ a little.

### Using your own data

```bash
python src/pair_data.py                  # rebuild data/pairs.json from data/images and data/masks
python src/split.py --out splits/mine.json
python src/fetch_weather.py              # after adding your seasons to SEASONS in that file
```

New dates also need weather. Add the season to `SEASONS` in `src/fetch_weather.py`
before running it.

## Running

Run everything from the repository root.

```bash
# 1. align each scene with its masks and add its weather field (once, ~15 minutes)
python src/prepare_cache.py

# 2. quick check that the whole pipeline runs (two tiny epochs)
python src/train.py --split bsearch --model wxh --smoke

# 3. train and test one model
python src/train.py --split bsearch --model wxh --seed 42
python src/test.py --run wxh-bsearch-s42

# ensemble of three seeds (their mean probability)
python src/test.py --run wxh-bsearch-s42,wxh-bsearch-s1,wxh-bsearch-s2 \
    --out outputs/test_results/wxh-bsearch-ens3

# 4. everything in the paper: 4 models x 3 splits x 3 seeds, plus the ensembles
./run_experiments.sh
```

A single run takes 20 to 30 minutes on our GPU (training stops once the smoothed
validation mIoU has not improved for 10 epochs). The full set of 36 runs takes
roughly 15 to 18 hours. You can run part of it, for example
`MODELS="base wxh" SPLITS=bsearch ./run_experiments.sh`.

Seeds 42, 1 and 2 are the ones in the paper. The numbers will not match ours to
the last digit, because GPU kernels are not fully deterministic, but they should
be close.

## How it works

**Inputs.** Three channels: co-pol (VV) in dB, cross-pol (VH) in dB, and their
difference, each standardised with the mean and standard deviation of the
training scenes. The cache stores the channels on the mask grid, together with
the reference labels and a mask of the pixels that count. A pixel counts only if
it is labelled ice or water and every SAR band is valid there.

**Weather.** For each scene date the predictors are computed in every grid cell
(about 9 km) and interpolated linearly onto a coarse copy of the scene grid, one
value per 320 m. Every 320 x 320 pixel window then gets its own vector: the mean
of that field over the labelled pixels in the window. This is done in the same
way in training and testing (`src/weather.py`).

**Training.** 320 x 320 random crops (40 per scene and epoch), rotations, flips,
a small scale change and radiometric jitter (`src/augment.py`). The loss is BCE
plus Dice. The checkpoint with the best 3-epoch running mean of the validation
mIoU is kept. All hyperparameters are in `src/config.py`.

**Testing.** Sliding windows with 50 % overlap over the whole scene, the
overlapping probabilities averaged, then a 0.5 threshold. `test.py` reports ice
IoU, water IoU and their mean (mIoU), pooled over all scored pixels of the split
and per scene.

**Splits.** Scenes within 4 days of each other always end up in the same split,
so a test scene never has a near copy in training. Every split contains all
three Sentinel-2 tiles and at least 12 % of each class. The shipped split files
can be regenerated exactly:

```bash
python src/split.py --val 0.15 --test 0.15 --n-iter 2000000 --seed 42 --out splits/bsearch.json
python src/make_year_split.py --year 2019 --out splits/test2019.json
python src/make_year_split.py --year 2020 --out splits/test2020.json
```

## Outputs

- `outputs/cache/`: one `.npz` per scene (channels, labels, valid mask, weather field)
- `outputs/runs/<run>/`: `best.pt`, `history.csv`, `config.json`
- `outputs/test_results/<run>/`: `report.json`, `report.md`, a confusion matrix,
  a per-scene IoU chart and one figure per scene

## Options

- `RIVERICE_DATA` and `RIVERICE_OUTPUT` move the data and output folders.
- `RIVERICE_WORKERS` sets the number of data-loader workers (default 6). Each
  worker holds a copy of the training scenes, so lower it if you run out of RAM.
- `train.py --mlflow` also logs parameters and metrics to a local MLflow database.
- Mixed precision is switched on only for GPUs with compute capability 7.0 or newer;
  older cards are faster in FP32.

## Citation

If you use this code, please cite the paper:

```
[CITATION]
```

## License

Apache License 2.0, see `LICENSE`.
