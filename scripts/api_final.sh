#!/usr/bin/env bash
# The held-out API run (GPT-6 Luna, retrieval ICL), AFTER tag arms-B exists and is pushed.
# Run it in YOUR terminal with OPENAI_API_KEY set:
#   caffeinate -i bash scripts/api_final.sh
# Safe to stop and rerun: a configuration that was read keeps its prompts and batch ids in runs/final_api/
# and is collected, not read or paid again. Finished configurations are skipped.
# MAX_USD (default 10) caps the whole run: a configuration is started only if its ceiling still fits.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv-api/bin/python
MAX_USD="${MAX_USD:-10}"
: "${OPENAI_API_KEY:?set OPENAI_API_KEY in this terminal first}"

git rev-parse -q --verify refs/tags/arms-B >/dev/null || { echo "tag arms-B is missing: nothing to run yet"; exit 1; }

echo "=== cost from validation prompts (no test read, no call)"
$PY -m src.final.api_arm estimate | tail -1 || exit 1
echo "limit for this run: USD $MAX_USD (MAX_USD=... to change)"
read -r -p "Start the held-out API run? [y/N] " ok; [ "$ok" = y ] || exit 0

mkdir -p runs/final_api
$PY -m src.final.api_arm run --max-usd "$MAX_USD" --approve-spend 2>&1 | tee -a runs/final_api/run.log
