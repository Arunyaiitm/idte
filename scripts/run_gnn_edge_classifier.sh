#!/usr/bin/env bash
# Run the full five-seed GraphSAGE edge-classifier experiment (Issue #10) inside the
# drug-trafficking-dev container and write validation/gnn-<name>-v0.1/.
#
#   cd /app && bash scripts/run_gnn_edge_classifier.sh                    # current labels: PROVISIONAL
#   cd /app && bash scripts/run_gnn_edge_classifier.sh --labels PATH      # independent labels
#
# Extra arguments go to scripts/run_gnn_edge_classifier.py.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python scripts/run_gnn_edge_classifier.py --name working-a \
  --hardware "${GNN_HARDWARE:-Apple M4 (10 cores), Docker linux/aarch64, CPU only}" "$@"
