#!/usr/bin/env bash
# CPU-quota / memory-limited container benchmarks.
# NOTE: these limit CPU *time* and RAM on the host CPU; they do not emulate a
# slower ARM core. Report them as "resource-constrained containers", not as
# Raspberry Pi results.
#
#   bash deployment/run_docker_benchmarks.sh runs/student_kd/seed42/export
set -euo pipefail

EXPORT_DIR=$(cd "${1:?usage: $0 <export-dir>}" && pwd)
OUT_DIR=$(pwd)/results/benchmarks
mkdir -p "$OUT_DIR"

# name cpus memory threads
PROFILES=(
  "edge-8c-8g  8 8g 8"
  "pi5-4c-4g   4 4g 4"
  "iot-2c-2g   2 2g 2"
)

for p in "${PROFILES[@]}"; do
  read -r NAME CPUS MEM THREADS <<<"$p"
  echo "== $NAME (cpus=$CPUS mem=$MEM)"
  docker run --rm --cpus="$CPUS" --memory="$MEM" \
    -v "$EXPORT_DIR":/models:ro -v "$(pwd)/deployment":/bench:ro -v "$OUT_DIR":/out \
    python:3.11-slim bash -c "
      pip install -q --no-cache-dir onnxruntime numpy psutil &&
      python /bench/benchmark_onnx.py --models /models/*.onnx --threads $THREADS \
        --label $NAME --out /out/docker_${NAME}.json"
done
