#!/usr/bin/env bash
# API stage B for BillSum: choose k in {1,2,3} for GPT-6 Luna on VALIDATION bills, N=200 and 1,000, TF-IDF retrieval.
# Run it in YOUR terminal with OPENAI_API_KEY set, AFTER scripts/api_stage_b.sh has finished (it uses the
# temperature setting found there). The test split is never read.
# Safe to stop and rerun: finished items are skipped and a submitted batch is collected, not sent again.
# Bills are long, so requests go in batches of CHUNK items to stay under the account's batch queue limit;
# if OpenAI rejects a batch for that limit, rerun with a smaller CHUNK (e.g. CHUNK=50 bash ...).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv-api/bin/python
O=runs/api_stage_b_billsum; mkdir -p $O/logs
CFG=runs/api_stage_b/config_openai.yaml
CHUNK="${CHUNK:-150}"; MAX_USD="${MAX_USD:-5}"
NS="200 1000"; KS="1 2 3"
[ -f $CFG ] || { echo "run scripts/api_stage_b.sh first ($CFG is missing)"; exit 1; }
: "${OPENAI_API_KEY:?set OPENAI_API_KEY in this terminal first}"

$PY -c "import rouge_score" 2>/dev/null || $PY -m pip install -q rouge-score==0.1.2 || exit 1

for N in $NS; do
  D=runs/api_inputs/billsum_n$N
  [ -f $D/val.jsonl ] || $PY scripts/export_api_inputs.py --task billsum --n $N --sampling random --out-dir $D || exit 1
done

run() {  # N k [extra args...]
  local N=$1 K=$2; shift 2
  local D=runs/api_inputs/billsum_n$N
  $PY scripts/run_api_billsum.py --provider openai --config $CFG --task billsum --template summarisation \
    --technique icl_retrieved --n-budget $N --k $K --pool $D/pool.jsonl --test $D/val.jsonl \
    --context-json $D/context.json --out $O/openai_n${N}_k${K}.jsonl --budget-usd 2 "$@"
}

echo "=== S0: cost estimate, no calls"
rm -f $O/*.estimate.json
for N in $NS; do for K in $KS; do
  run $N $K --mode batch --dry-run > $O/logs/dry_n${N}_k${K}.log 2>&1 \
    || { echo "dry run failed:"; tail -5 $O/logs/dry_n${N}_k${K}.log; exit 1; }
done; done
MAX_USD=$MAX_USD $PY - <<'PY' || exit 1
import glob, json, os
usd = sum(json.load(open(f))["usd_batch_ceiling"] for f in glob.glob("runs/api_stage_b_billsum/*.estimate.json"))
print(f"whole grid (still to run), batch price, upper estimate: USD {usd:.2f}")
if usd > float(os.environ["MAX_USD"]):
    raise SystemExit("above the limit: stop and report it")
PY
read -r -p "Continue with paid calls? [y/N] " ok; [ "$ok" = y ] || exit 0

for N in $NS; do for K in $KS; do
  total=$(wc -l < runs/api_inputs/billsum_n$N/val.jsonl)
  lim=0
  while [ $lim -lt $total ]; do
    lim=$((lim + CHUNK)); [ $lim -gt $total ] && lim=$total
    echo "$(date +%H:%M) N=$N k=$K up to $lim/$total"
    run $N $K --mode batch --limit $lim --approve-spend >> $O/logs/openai_n${N}_k${K}.log 2>&1 \
      || { echo "stopped:"; tail -5 $O/logs/openai_n${N}_k${K}.log; exit 1; }
    have=$(wc -l < $O/openai_n${N}_k${K}.jsonl 2>/dev/null || echo 0)
    [ $have -ge $lim ] || { echo "only $have of $lim answered; see $O/logs/openai_n${N}_k${K}.log, then rerun"; exit 1; }
  done
done; done

$PY scripts/select_api_billsum.py --dir $O --inputs runs/api_inputs --out $O/selection.json \
  && echo "DONE: selection written to $O/selection.json"
