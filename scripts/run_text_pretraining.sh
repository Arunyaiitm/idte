#!/usr/bin/env bash
# Run the pre-trained text model (ECB+ pre-training, IDTE fine-tuning; Issue #10 follow-up)
# inside the drug-trafficking-dev container and write validation/text-pretrain-<name>-v0.1/.
# Needs the encoder under data/models/ (see config/text_pretraining.yaml). About 1.5 h on CPU.
#
#   cd /app && bash scripts/run_text_pretraining.sh                    # current labels: PROVISIONAL
#   cd /app && bash scripts/run_text_pretraining.sh --labels PATH      # independent labels
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec python scripts/run_text_pretraining.py --name working-a \
  --hardware "${GNN_HARDWARE:-Apple M4 (10 cores), Docker linux/aarch64, CPU only}" "$@"
