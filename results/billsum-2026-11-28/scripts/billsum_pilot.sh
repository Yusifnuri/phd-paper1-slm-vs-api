#!/usr/bin/env bash
# BillSum validation pilot at N=200: ROUGE-L tuning, two replicates per arm. Validation rows only.
set -euo pipefail
source ~/vault/Defaukt/paper1/env.sh
OUT=runs/billsum_pilot; mkdir -p $OUT; FA=$OUT/frozen_arms.json
trap 'echo "PILOT_FAILED line $LINENO $(date -u +%T)"' ERR
step() { echo "=== $1 $(date -u +%T)"; }
M="python -m src.train.train --model qwen3-4b --task billsum --n 200"
IO="--results $OUT/ft.jsonl --predictions-dir $OUT/predictions --checkpoint-dir $OUT/checkpoints"
ICL="python scripts/run_icl.py --model qwen3-4b --task billsum --technique icl_retrieved --n 200 --retriever tfidf --frozen-arms $FA --results $OUT/icl.jsonl --predictions-dir $OUT/predictions"
step icl_tune; $ICL --replicate 0 --tune
step ft_tune; $M --replicate 0 --tune --gen-batch 32 --frozen-arms $FA --results $OUT/tune.jsonl
for R in 1 2; do
  step ft_final_$R; $M --replicate $R --frozen-arms $FA --gen-eval --gen-limit 300 --gen-batch 32 $IO
  step icl_final_$R; $ICL --replicate $R --eval-limit 300
done
echo "PILOT_DONE $(date -u +%T)"
