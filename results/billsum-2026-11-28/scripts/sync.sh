#!/usr/bin/env bash
# Copy small result files (no adapters, predictions or embeddings) from the server into the repo.
set -euo pipefail
R=/Users/yusifnuri/phd-paper1-slm-vs-api/results/billsum-2026-11-28
mkdir -p "$R"
ssh -o BatchMode=yes -o ConnectTimeout=20 -o HostKeyAlias=h200-madrid jovyan@100.127.186.53 \
  'cd ~/paper1/runs && tar -c --exclude=predictions --exclude=checkpoints --exclude="*.lock" billsum_smoke billsum_pilot' | tar -x -C "$R"
