#!/usr/bin/env bash
# API stage B (protocol section 14, S3): choose k for the two APIs on BANKING77 VALIDATION rows.
# Run it in YOUR terminal where OPENAI_API_KEY is set (PROVIDERS="openai anthropic" adds Claude Haiku). The test split is never read.
#   S0  dry run: cost of the whole grid, no call
#   T   temperature=0 acceptance, 50 items per provider (a rejected request is not billed)
#   S3  k in {4,8,16,32,64} at N=200, 1,000, 3,000, batch mode (half price), then one grid-edge extension
# Safe to stop and rerun: finished items are skipped and a submitted batch is collected, not sent again.
# Expected spend about USD 2 in total (estimate); every configuration also has its own hard budget gate.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv-api/bin/python
O=runs/api_stage_b; mkdir -p $O/logs
NS="200 1000 3000"; KS="4 8 16 32 64"; PROVIDERS="${PROVIDERS:-openai}"   # GPT-6 Luna only (deviation 1); Haiku is secondary and not run
case " $PROVIDERS " in *" openai "*) : "${OPENAI_API_KEY:?set OPENAI_API_KEY in this terminal first}";; esac
case " $PROVIDERS " in *" anthropic "*) : "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY in this terminal first}";; esac
export PROVIDERS

for N in $NS; do
  D=runs/api_inputs/b77_n$N
  S=random; [ $N = 200 ] && S=stratified
  [ -f $D/val.jsonl ] || $PY scripts/export_api_inputs.py --task banking77 --n $N --sampling $S --out-dir $D || exit 1
done

run() {  # provider N k out config [extra args...]
  local P=$1 N=$2 K=$3 OUT=$4 CFG=$5; shift 5
  local D=runs/api_inputs/b77_n$N
  $PY -m src.api.run --provider $P --config $CFG --task banking77 --template classification \
    --technique icl_retrieved --n-budget $N --k $K --pool $D/pool.jsonl --test $D/val.jsonl \
    --context-json $D/context.json --out $OUT --budget-usd 0.40 --cache-dir runs/emb_cache "$@"
}

echo "=== S0: cost estimate, no calls"
for P in $PROVIDERS; do for N in $NS; do for K in $KS; do
  run $P $N $K $O/${P}_n${N}_k${K}.jsonl configs/api_models.yaml --mode batch --dry-run \
    > $O/logs/dry_${P}_n${N}_k${K}.log 2>&1 || { echo "dry run failed:"; tail -5 $O/logs/dry_${P}_n${N}_k${K}.log; exit 1; }
done; done; done
$PY - <<'PY' || exit 1
import glob, json, os
usd = sum(json.load(open(f))["usd_batch_ceiling"] for f in glob.glob("runs/api_stage_b/*_n*_k*.jsonl.estimate.json")
          if os.path.basename(f).split("_")[0] in os.environ["PROVIDERS"].split())
print(f"whole grid, batch price, upper estimate: USD {usd:.2f}")
if usd > 4:
    raise SystemExit("more than USD 4: stop and report it")
PY
read -r -p "Continue with paid calls? [y/N] " ok; [ "$ok" = y ] || exit 0

echo "=== T: is temperature=0 accepted?"
for P in $PROVIDERS; do
  sed "/^  $P:/,/supports_temperature/ s/supports_temperature: false/supports_temperature: true/" configs/api_models.yaml > $O/config_temp_$P.yaml
  T=$O/temperature_$P.jsonl
  [ -f $O/config_$P.yaml ] && continue
  run $P 200 8 $T $O/config_temp_$P.yaml --mode sync --limit 50 --approve-spend > $O/logs/temperature_$P.log 2>&1
  n=0; [ -f $T ] && n=$(wc -l < $T | tr -d ' ')
  if [ "$n" = 50 ]; then cp $O/config_temp_$P.yaml $O/config_$P.yaml; echo "$P: temperature=0 accepted (50/50)"
  else cp configs/api_models.yaml $O/config_$P.yaml; echo "$P: temperature=0 not accepted ($n/50 answered)"; grep -m1 -i error $O/logs/temperature_$P.log | cut -c1-200; fi
done

wave() {  # N k...
  local N=$1; shift
  for P in $PROVIDERS; do for K in "$@"; do
    run $P $N $K $O/${P}_n${N}_k${K}.jsonl $O/config_$P.yaml --mode batch --approve-spend \
      > $O/logs/${P}_n${N}_k${K}.log 2>&1 || echo "FAILED: $P n$N k$K (see $O/logs/${P}_n${N}_k${K}.log)" &
  done; done
  wait
}
echo "=== S3: batches can take from minutes to hours; leave this terminal open (rerunning is safe)"
for N in $NS; do echo "--- N=$N $(date +%T)"; wave $N $KS; done

# one extension where the winner sits on an edge of the grid
$PY scripts/select_api_k.py --dir $O --inputs runs/api_inputs --extensions > $O/extensions.txt || exit 1
while read -r P N K; do
  echo "--- extension $P N=$N k=$K"
  run $P $N $K $O/${P}_n${N}_k${K}.jsonl $O/config_$P.yaml --mode batch --approve-spend > $O/logs/${P}_n${N}_k${K}.log 2>&1 \
    || echo "FAILED: $P n$N k$K"
done < $O/extensions.txt
$PY scripts/select_api_k.py --dir $O --inputs runs/api_inputs --out $O/selection.json && echo "DONE: selection written to $O/selection.json"
