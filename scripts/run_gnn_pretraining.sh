#!/usr/bin/env bash
# Run GraphSAGE with and without pre-training on public data (Issue #10 follow-up) inside the
# drug-trafficking-dev container and write validation/gnn-pretrain-<name>-v0.1/.
#
#   cd /app && bash scripts/run_gnn_pretraining.sh                    # current labels: PROVISIONAL
#   cd /app && bash scripts/run_gnn_pretraining.sh --labels PATH      # independent labels
#
# Extra arguments go to scripts/run_gnn_pretraining.py.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python scripts/run_gnn_pretraining.py --name working-a \
  --hardware "${GNN_HARDWARE:-Apple M4 (10 cores), Docker linux/aarch64, CPU only}" "$@"
