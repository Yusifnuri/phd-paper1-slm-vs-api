#!/usr/bin/env bash
# BillSum timing on 50 validation bills (smoke arms are kept apart from the real frozen arms).
set -euo pipefail
source ~/vault/Defaukt/paper1/env.sh
OUT=runs/billsum_smoke; mkdir -p $OUT; FA=$OUT/frozen_arms_SMOKE.json
trap 'echo "SMOKE_FAILED line $LINENO $(date -u +%T)"' ERR
step() { echo "=== $1 $(date -u +%T)"; }
step compare_retrievers
python scripts/run_icl.py --model qwen3-4b --task billsum --technique icl_retrieved --n 200 --replicate 0 --compare-retrievers --frozen-arms $FA --results $OUT/icl.jsonl
step icl_tune_50
python scripts/run_icl.py --model qwen3-4b --task billsum --technique icl_retrieved --n 200 --replicate 0 --tune --retriever bge-head --eval-limit 50 --frozen-arms $FA --results $OUT/icl.jsonl
step ft_tune_smoke
python -m src.train.train --model qwen3-4b --task billsum --n 200 --replicate 0 --tune --max-steps 40 --gen-limit 50 --frozen-arms $FA --results $OUT/tune.jsonl
echo "SMOKE_DONE $(date -u +%T)"
