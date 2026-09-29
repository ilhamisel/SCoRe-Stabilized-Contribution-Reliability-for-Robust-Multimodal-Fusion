#!/usr/bin/env bash
# Train SCoRe on the frozen configuration across the ten pre-declared seeds and
# evaluate each one on the full 59-condition benchmark.
#
#   bash scripts/run_umcb.sh [config] [dataset]
#
# Seeds are fixed at 0-9 before any run, so "how many seeds" is not a decision
# taken after seeing results.

set -euo pipefail

CONFIG="${1:-configs/score_frozen.yaml}"
DATASET="${2:-mosei}"
DATA="data/processed/${DATASET}.npz"
SEEDS=(0 1 2 3 4 5 6 7 8 9)

if [ ! -f "$DATA" ]; then
    echo "missing $DATA -- see docs/data.md" >&2
    exit 1
fi

python -m score.verify_config "$CONFIG"

for seed in "${SEEDS[@]}"; do
    out="runs/$(basename "${CONFIG%.yaml}")_${DATASET}_seed${seed}"
    if [ -f "$out/umcb.csv" ]; then
        echo "seed $seed already complete, skipping"
        continue
    fi
    echo "=== seed $seed ==="
    python -m score.train --config "$CONFIG" --seed "$seed" \
                          --data "$DATA" --out "$out"
    python -m score.evaluate --checkpoint "$out/model.pt" \
                             --protocol umcb --data "$DATA"
done

python scripts/collect_results.py "runs" --dataset "$DATASET"
