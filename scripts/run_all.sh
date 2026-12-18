#!/bin/bash
# Run the whole example: data -> Teacher -> Student -> HLS C simulation -> benchmark.
# Usage: scripts/run_all.sh [--quick] [--config FILE]
#   --quick   smoke test with tiny samples and a few epochs (outputs in <output_dir>/quick)
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_USE_LEGACY_KERAS=1
for step in 01_make_data 02_train_teacher 03_distill 04_convert_hls 05_benchmark; do
    echo "===== $step ====="
    python "scripts/$step.py" "$@"
done
