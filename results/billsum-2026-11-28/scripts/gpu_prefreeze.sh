#!/usr/bin/env bash
# All GPU work that must precede the freeze: replicate-0 tuning of every arm (validation rows only).
# Resumable: an arm already frozen in $FA is skipped. Run from a code directory given as $1.
set -uo pipefail
CODE=$1
source ~/vault/Defaukt/paper1/env.sh
cd "$CODE"; export GIT_COMMIT=$(cat GIT_COMMIT)
OUT=runs/prefreeze; mkdir -p $OUT; FA=$OUT/frozen_arms.json
step() { echo "=== $1 $(date -u +%T)"; }
frozen() { [ -f $FA ] && grep -q "$1" $FA; }
try() { "$@" || echo "STEP_FAILED: $* $(date -u +%T)"; }
while pgrep -f "[b]illsum_vllm.sh" >/dev/null; do sleep 30; done
# BillSum N=200 fine-tuned arm from the vLLM run, if it finished (same code path for BillSum)
python - <<'PY'
import json, os
src = os.path.expanduser("~/vault/Defaukt/paper1/code-792322d5803437e3b00871301ec36ceaf6fbc77d/runs/billsum_vllm/frozen_arms.json")
dst = "runs/prefreeze/frozen_arms.json"
if os.path.exists(src):
    a = json.load(open(src)); b = json.load(open(dst)) if os.path.exists(dst) else {}
    for k, v in a.items(): b.setdefault(k, v)
    json.dump(b, open(dst, "w"), indent=1, sort_keys=True)
    print("merged", list(a))
PY
for N in 200 1000 3000; do
  S=random; [ $N = 200 ] && S=stratified
  frozen "banking77|knn:BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a|knn|n$N|" || { step knn_$N; try python -m src.baselines.knn --n $N --sampling $S --replicate 0 --tune --frozen-arms $FA --results $OUT/knn.jsonl; }
  frozen "banking77|Qwen/Qwen3-4B-Instruct-2507|icl_retrieved|n$N|$S" || { step icl_$N; try python scripts/run_icl.py --model qwen3-4b --technique icl_retrieved --n $N --sampling $S --replicate 0 --tune --frozen-arms $FA --results $OUT/icl.jsonl; }
  frozen "banking77|Qwen/Qwen3-4B-Instruct-2507|lora|n$N|$S" || { step ft_$N; try python -m src.train.train --model qwen3-4b --n $N --sampling $S --replicate 0 --tune --frozen-arms $FA --results $OUT/tune.jsonl; }
done
step b77_done
step billsum_retriever
try python scripts/run_icl.py --model qwen3-4b --task billsum --technique icl_retrieved --n 1000 --replicate 0 --compare-retrievers --frozen-arms $FA --results $OUT/billsum_icl.jsonl
BEST=$(python -c "
import json
r=[json.loads(x) for x in open('$OUT/billsum_icl.jsonl')]
print([d for d in r if d['status']=='retriever_comparison'][-1]['comparison']['best'])")
echo "retriever=$BEST"
for N in 200 1000 3000; do
  frozen "billsum|Qwen/Qwen3-4B-Instruct-2507|icl_retrieved|n$N|" || { step billsum_icl_$N; try python scripts/run_icl.py --model qwen3-4b --task billsum --technique icl_retrieved --n $N --replicate 0 --tune --retriever $BEST --frozen-arms $FA --results $OUT/billsum_icl.jsonl; }
done
for N in 200 1000 3000; do
  frozen "billsum|Qwen/Qwen3-4B-Instruct-2507|lora|n$N|" || { step billsum_ft_$N; try python -m src.train.train --model qwen3-4b --task billsum --n $N --replicate 0 --tune --gen-engine vllm --frozen-arms $FA --results $OUT/billsum_tune.jsonl --checkpoint-dir $OUT/checkpoints; }
done
echo "PREFREEZE_DONE $(date -u +%T)"
