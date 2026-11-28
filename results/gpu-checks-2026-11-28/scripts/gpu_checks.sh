#!/usr/bin/env bash
# GPU checks of L-42 (validation rows only): tuning, three repeats at two N, dry runs.
set -euo pipefail
source ~/vault/Defaukt/paper1/env.sh
OUT=runs/checks; mkdir -p $OUT; FA=$OUT/frozen_arms.json
trap 'echo "CHECKS_FAILED line $LINENO $(date -u +%T)"' ERR
step() { echo "=== $1 $(date -u +%T)"; }
# resumable: a tuned arm that is already frozen and a finished repeat set are skipped
frozen() { [ -f $FA ] && grep -q "$1" $FA; }
if ! frozen "|knn|n200|"; then
step knn_tune
python -m src.baselines.knn --n 200 --sampling stratified --replicate 0 --tune --frozen-arms $FA --results $OUT/knn.jsonl
fi
if ! frozen "|icl_retrieved|n200|"; then
step icl_tune
python scripts/run_icl.py --model qwen3-4b --technique icl_retrieved --n 200 --sampling stratified --replicate 0 --tune --frozen-arms $FA --results $OUT/icl.jsonl
fi
for N in 200 1000; do
  S=random; [ $N = 200 ] && S=stratified
  if ! frozen "|lora|n$N|"; then
  step ft_tune_$N
  python -m src.train.train --model qwen3-4b --n $N --sampling $S --replicate 0 --tune --frozen-arms $FA --results $OUT/tune.jsonl
  fi
  [ -f $OUT/repeat_n$N/summary.json ] && continue
  step repeats_$N
  python scripts/repeat_runs.py --times 3 --out-dir $OUT/repeat_n$N -- --model qwen3-4b --n $N --sampling $S --replicate 1 --frozen-arms $FA
done
step dry_runs
python -m src.final.run_final configs --frozen-arms $FA --out $OUT/final_configs.json
for T in knn icl_retrieved lora; do
  H=$(python - "$T" <<'PY'
import json, sys
c = json.load(open("runs/checks/final_configs.json"))["configs"]
print(next(h for h, e in sorted(c.items()) if e["config"]["technique"] == sys.argv[1] and e["config"]["n"] == 200
           and e["config"]["replicate"] == 1 and e["config"]["sampling"] == "stratified"))
PY
)
  EXTRA=""; [ $T = lora ] && EXTRA="--adapter-dir $(echo $PWD/$OUT/repeat_n200/repeat1/checkpoints/*__strat)"
  step dry_$T
  python -m src.final.run_final dry-run --config-hash $H --final-configs $OUT/final_configs.json --frozen-arms $FA --out-dir $OUT/dry $EXTRA
done
echo "CHECKS_DONE $(date -u +%T)"
