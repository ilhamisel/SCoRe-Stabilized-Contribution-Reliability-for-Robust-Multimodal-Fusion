#!/usr/bin/env bash
# The component ablation.  Each configuration differs from the frozen one in
# exactly one field, so the difference between two rows is attributable.
#
#   bash scripts/ablation.sh [dataset]

set -euo pipefail

DATASET="${1:-mosei}"

for cfg in configs/ablation_no_ema.yaml \
           configs/ablation_mse_matching.yaml \
           configs/score_no_ranking.yaml \
           configs/score_frozen.yaml \
           configs/exact_shapley.yaml; do
    echo "=== $cfg ==="
    bash scripts/run_umcb.sh "$cfg" "$DATASET"
done
