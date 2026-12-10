#!/usr/bin/env bash
# Run every main experiment with several seeds, then aggregate.
#
#   bash scripts/run_experiments.sh                 # all experiments, seeds 42 43 44
#   SEEDS="42" bash scripts/run_experiments.sh mamba3_triplet mamba2_triplet
#
# The student needs a trained teacher, so it is run separately:
#   python -m src.train --config configs/experiments/student_kd.yaml --seed 42 \
#       --set distillation.teacher_checkpoint=runs/mamba3_triplet/seed42/best.pt
set -euo pipefail

SEEDS=${SEEDS:-"42 43 44"}
EXPERIMENTS=${*:-"mamba1_triplet mamba2_triplet mamba3_triplet mamba3_ntxent mamba3_triplet_human_only mamba3_triplet_spm banglabert_triplet"}

for exp in $EXPERIMENTS; do
  for seed in $SEEDS; do
    if [[ -f runs/$exp/seed$seed/test_metrics.json ]]; then
      echo "✓ $exp seed $seed already done — skipping"; continue
    fi
    echo "▶ $exp seed $seed"
    python -m src.train --config "configs/experiments/$exp.yaml" --seed "$seed"
  done
done

python scripts/aggregate_results.py
