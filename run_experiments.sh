#!/usr/bin/env bash
# Train and test the four models on the three splits with three seeds each,
# then score the three-seed ensembles. Runs one job at a time.
set -euo pipefail
cd "$(dirname "$0")"

SPLITS=${SPLITS:-"bsearch test2019 test2020"}
MODELS=${MODELS:-"base wx wx30 wxh"}
SEEDS=${SEEDS:-"42 1 2"}

python src/prepare_cache.py

for split in $SPLITS; do
  for model in $MODELS; do
    runs=()
    for seed in $SEEDS; do
      run="$model-$split-s$seed"
      python src/train.py --split "$split" --model "$model" --seed "$seed" --run-name "$run"
      python src/test.py --run "$run"
      runs+=("$run")
    done
    if [ "${#runs[@]}" -gt 1 ]; then
      python src/test.py --run "$(IFS=,; echo "${runs[*]}")" \
        --out "outputs/test_results/$model-$split-ens${#runs[@]}"
    fi
  done
done
