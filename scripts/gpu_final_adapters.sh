#!/usr/bin/env bash
# Train the BANKING77 fine-tuned adapters of the confirmatory campaign (replicates 1..R) BEFORE the tags.
# Training reads validation rows only (never the test split), so it needs no tag and no ledger line; the
# held-out evaluation later loads these adapters through src/final/run_final.py (check_adapter binds each
# adapter to its arm, replicate, pool hash and stop step).
#
# Order is cheapest cell first, so an interrupted run leaves whole cells: N=200 stratified (R=8), N=200 random
# pool (3), N=1,000 (R=8), N=3,000 (R=8). Resumable: a finished adapter has a marker and is skipped.
# Usage (server): bash gpu_final_adapters.sh <code dir>     [env var ONLY="n200 n1000 n3000" limits cells]
set -uo pipefail
CODE=$1
source ~/vault/Defaukt/paper1/env.sh
cd "$CODE"; export GIT_COMMIT=$(cat GIT_COMMIT)
OUT=runs/final_adapters; mkdir -p $OUT/done
FA=$OUT/frozen_arms.json
[ -f $FA ] || cp runs/prefreeze/frozen_arms.json $FA        # a copy: the campaign file may still change
sha256sum $FA | tee $OUT/frozen_arms.sha256
step() { echo "=== $1 $(date -u +%T)"; }
ONLY=${ONLY:-"n200 n200r n1000 n3000"}
run() {  # name N sampling arm-sampling replicate
  local tag="$1_r$5"
  [ -f $OUT/done/$tag ] && return 0
  step "$tag"
  python -m src.train.train --model qwen3-4b --n $2 --sampling $3 --arm-sampling $4 --replicate $5 \
      --frozen-arms $FA --results $OUT/final_train.jsonl --checkpoint-dir $OUT/adapters \
      && touch $OUT/done/$tag || echo "STEP_FAILED: $tag $(date -u +%T)"
}
for cell in $ONLY; do
  case $cell in
    n200)  for r in 1 2 3 4 5 6 7 8; do run n200 200 stratified stratified $r; done ;;
    n200r) for r in 1 2 3;           do run n200r 200 random stratified $r; done ;;
    n1000) for r in 1 2 3 4 5 6 7 8; do run n1000 1000 random random $r; done ;;
    n3000) for r in 1 2 3 4 5 6 7 8; do run n3000 3000 random random $r; done ;;
  esac
done
echo "FINAL_ADAPTERS_DONE $(date -u +%T)"
