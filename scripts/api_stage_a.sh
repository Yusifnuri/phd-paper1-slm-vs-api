#!/usr/bin/env bash
# API stage A, validation rows only (protocol section 14, S1-S2): 20 then 200 BANKING77 validation items per
# provider, k=8, synchronous. Run it in YOUR terminal where OPENAI_API_KEY and ANTHROPIC_API_KEY are set.
# Each run has a hard budget gate (the runner refuses to start above it). The test split is never read.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OPENAI_API_KEY:?set OPENAI_API_KEY in this terminal first}"
: "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY in this terminal first}"
PY=.venv-api/bin/python
D=runs/api_inputs/b77_n200
O=runs/api_smoke
for P in openai anthropic; do
  for L in 20 200; do
    BUD=0.05; [ "$L" = 200 ] && BUD=0.10
    echo "=== $P first $L validation items (budget gate \$$BUD)"
    $PY -m src.api.run --provider "$P" --task banking77 --template classification --technique icl_retrieved \
      --n-budget 200 --k 8 --pool $D/pool.jsonl --test $D/val.jsonl --context-json $D/context.json \
      --out "$O/${P}_first${L}.jsonl" --budget-usd "$BUD" --mode sync --limit "$L" --approve-spend \
      --cache-dir runs/emb_cache 2>&1 | grep -vE "Warning|warn|it/s" | tail -4
  done
done
echo "DONE: tell Claude; results are in $O"
