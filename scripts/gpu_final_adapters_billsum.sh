#!/usr/bin/env bash
# Train the BillSum fine-tuned adapters of the confirmatory campaign (N=200 and 1,000, replicates 1..5; no
# N=3,000, L-45) BEFORE the tags. Training and its validation loss read train and validation rows only, so no
# tag and no ledger line are needed; src/final/run_final.py later checks and loads these adapters. No summaries
# are generated here. Same defaults as the tuning runs (batch, micro-batch, max length): do not add flags.
# Resumable: a finished adapter has a marker and is skipped.
# Usage (server): bash gpu_final_adapters_billsum.sh <code dir>     [env var ONLY="n200 n1000" limits cells]
set -uo pipefail
CODE=$1
source ~/vault/Defaukt/paper1/env.sh
cd "$CODE"; export GIT_COMMIT=$(cat GIT_COMMIT)
OUT=runs/final_adapters_billsum; mkdir -p $OUT/done
FA=$OUT/frozen_arms.json
[ -f $FA ] || cp runs/prefreeze/frozen_arms.json $FA        # a copy: the campaign file may still change
sha256sum $FA | tee $OUT/frozen_arms.sha256
step() { echo "=== $1 $(date -u +%T)"; }
ONLY=${ONLY:-"n200 n1000"}
for cell in $ONLY; do
  n=${cell#n}
  for r in 1 2 3 4 5; do
    tag="${cell}_r$r"
    [ -f $OUT/done/$tag ] && continue
    step "$tag"
    python -m src.train.train --model qwen3-4b --task billsum --n $n --replicate $r \
        --frozen-arms $FA --results $OUT/final_train.jsonl --checkpoint-dir $OUT/adapters \
        && touch $OUT/done/$tag || echo "STEP_FAILED: $tag $(date -u +%T)"
  done
done
echo "FINAL_ADAPTERS_DONE $(date -u +%T)"
