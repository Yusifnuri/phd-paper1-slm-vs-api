#!/usr/bin/env bash
# BillSum N=200 tuning and two finals with the vLLM engine (L-44); validation rows only.
set -euo pipefail
source ~/vault/Defaukt/paper1/env.sh
OUT=runs/billsum_vllm; FA=$OUT/frozen_arms.json; mkdir -p $OUT
trap 'echo "VLLM_FAILED line $LINENO $(date -u +%T)"' ERR
step() { echo "=== $1 $(date -u +%T)"; }
M="python -m src.train.train --model qwen3-4b --task billsum --n 200"
IO="--results $OUT/ft.jsonl --predictions-dir $OUT/predictions --checkpoint-dir $OUT/checkpoints"
step ft_tune_vllm; $M --replicate 0 --tune --gen-engine vllm --frozen-arms $FA --results $OUT/tune.jsonl --checkpoint-dir $OUT/checkpoints
for R in 1 2; do step ft_final_$R; $M --replicate $R --frozen-arms $FA --gen-eval --gen-limit 300 $IO; done
echo "VLLM_DONE $(date -u +%T)"
