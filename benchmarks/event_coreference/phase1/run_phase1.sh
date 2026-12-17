#!/usr/bin/env bash
# Issue #8 Phase 1: faithful reproduction of lemma_ce_coref (Ahmed et al., ACL Findings 2023)
# on ECB+, using the authors' released D_small cross-encoder. Run from the repository root:
#
#   bash benchmarks/event_coreference/phase1/run_phase1.sh            # everything
#   STEPS="fetch prepare heuristic baselines" bash .../run_phase1.sh   # a subset
#   RUN_NAME=phase1_rerun bash .../run_phase1.sh                       # separate run folder; results/phase1_rerun_results.*
#
# Steps: fetch prepare heuristic baselines dsmall_lh dsmall_lhora validate collect
# Third-party code, data and weights go to the git-ignored data/benchmarks/.
set -euo pipefail

METHOD_URL=https://github.com/ahmeshaf/lemma_ce_coref.git
METHOD_COMMIT=55cc6185b5ae901d9f5375bc90cb96820aa38581
DATA_URL=https://github.com/cltl/ecbPlus.git
DATA_COMMIT=3aa071e12fd08fc0705b16bb1841e7a9c5c22420
ECBPLUS_ZIP_SHA256=fe6ac2d76d8f7015f773ccc969927d7f3c33b331ed643b71efe31f28373eca90
MENTION_MAP_SHA256=ca85fc26c5ee584533c640f360970ce5be2932c074443dea1c54d2179ac6bb7b
# Released D_small checkpoint, linked from the authors' PleaseRunThis.ipynb
MODEL_URL="https://www.dropbox.com/s/rgvj73vt6wryhn6/ecb_small.zip?dl=1"
MODEL_SHA256=ce57858bd8d1ca953fc666158f635d1411ceb63dce5d3449971962f145977849

ROOT=$(git rev-parse --show-toplevel)
B=$ROOT/data/benchmarks
RUN_NAME=${RUN_NAME:-phase1}
RUN=$B/runs/$RUN_NAME
COMPOSE="docker compose -f $ROOT/benchmarks/event_coreference/docker-compose.yml"
EXEC="$COMPOSE exec -T -w /bench/data/benchmarks/runs/$RUN_NAME/lemma_ce_coref coref-bench"
STEPS=${STEPS:-"fetch prepare heuristic baselines dsmall_lh dsmall_lhora validate collect"}

sha() { shasum -a 256 "$1" | awk '{print $1}'; }
check() { [ "$(sha "$1")" = "$2" ] || { echo "SHA256 mismatch: $1" >&2; exit 1; }; }
has() { [[ " $STEPS " == *" $1 "* ]]; }

$COMPOSE up -d --build

if has fetch; then
  mkdir -p "$B/src" "$B/models"
  [ -d "$B/src/lemma_ce_coref" ] || git clone -q "$METHOD_URL" "$B/src/lemma_ce_coref"
  [ -d "$B/src/ecbPlus" ] || git clone -q "$DATA_URL" "$B/src/ecbPlus"
  git -C "$B/src/lemma_ce_coref" checkout -q "$METHOD_COMMIT"
  git -C "$B/src/ecbPlus" checkout -q "$DATA_COMMIT"
  check "$B/src/ecbPlus/ECB+_LREC2014/ECB+.zip" "$ECBPLUS_ZIP_SHA256"
  check "$B/src/lemma_ce_coref/datasets/ecb/mention_map.pkl" "$MENTION_MAP_SHA256"
  [ -f "$B/models/ecb_small.zip" ] || curl -sSL -o "$B/models/ecb_small.zip" "$MODEL_URL"
  check "$B/models/ecb_small.zip" "$MODEL_SHA256"
fi

if has prepare; then
  # Fresh copy of the pinned method; remove every output the repository ships so that
  # all key files, heuristic pairs and scores below are produced by this run.
  rm -rf "$RUN/lemma_ce_coref" "$RUN/logs" && mkdir -p "$RUN/logs"
  mkdir -p "$RUN/lemma_ce_coref"
  git -C "$B/src/lemma_ce_coref" archive --format=tar "$METHOD_COMMIT" | tar -x -C "$RUN/lemma_ce_coref"
  ( cd "$RUN/lemma_ce_coref/datasets/ecb" && rm -f ./*.keyfile && rm -rf lh lh_oracle dpos && mkdir lh lh_oracle dpos )
  # Minimal patch: run on CPU, and pass the caller's `long` flag through (see README).
  ( cd "$RUN/lemma_ce_coref" && patch -s -p1 < "$ROOT/benchmarks/event_coreference/phase1/lemma_ce_coref_cpu.patch" )
  unzip -q -o "$B/models/ecb_small.zip" -d "$RUN/lemma_ce_coref"
fi

run() {  # run <log> <python code>
  $EXEC /usr/bin/time -v python -c "import time; t=time.time()
$2
print('ELAPSED_S', round(time.time()-t, 1))" > "$RUN/logs/$1" 2>&1
  grep -v "Predicting:\|Generating Similarities" "$RUN/logs/$1" | grep -E "ecb test|^& |Test |ELAPSED|Maximum resident" || true
}

has heuristic && run heuristic_ecb.log "from heuristic import lh, lh_oracle
lh('ecb', threshold=0.05); lh_oracle('ecb', threshold=0.05)"

has baselines && run baselines_ecb_test.log "from prediction import predict
predict('ecb', 'test', heu='lh'); predict('ecb', 'test', heu='lh_oracle')"

DSMALL="from prediction import save_dpos_scores, get_dpos, predict_with_dpos"
has dsmall_lh && run lh_dsmall_ecb_test.log "$DSMALL
save_dpos_scores('ecb', 'test', './ecb_small/', heu='lh', text_key='bert_sentence', max_sentence_len=512, long=False)
predict_with_dpos('ecb', 'test', get_dpos('ecb', 'lh', 'test'), heu='lh')"

has dsmall_lhora && run lhora_dsmall_ecb_test.log "$DSMALL
save_dpos_scores('ecb', 'test', './ecb_small/', heu='lh_oracle', text_key='bert_sentence', max_sentence_len=512, long=False)
predict_with_dpos('ecb', 'test', get_dpos('ecb', 'lh_oracle', 'test'), heu='lh_oracle')"

has validate && $COMPOSE exec -T coref-bench python benchmarks/event_coreference/phase1/validate_split.py > /dev/null \
  && echo "split validation -> benchmarks/event_coreference/phase1/results/split_validation.json"
if has collect; then
  if [ "$RUN_NAME" = phase1 ]; then
    $COMPOSE exec -T coref-bench python benchmarks/event_coreference/phase1/collect_results.py
  else
    $COMPOSE exec -T coref-bench python benchmarks/event_coreference/phase1/collect_results.py \
      --data "/bench/data/benchmarks/runs/$RUN_NAME/lemma_ce_coref/datasets/ecb" --logs "/bench/data/benchmarks/runs/$RUN_NAME/logs" \
      --out "${RUN_NAME}_results"
  fi
fi
