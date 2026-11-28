# BillSum timing run and N=200 pilot, 2026-11-28, validation rows only, exploratory

Code `792322d`, same server. No test row was read. Scripts in `scripts/`; `scripts/sync.sh` copies the small
result files here (adapters and predictions stay on the server under `runs/billsum_*`).

## Timing run (`billsum_smoke/`, 50 bills, generation batch 8; its arms are NOT real arms)
- Retriever comparison (ROUGE-L of retrieved vs gold summaries, 300 bills): tfidf 0.172, bge-head 0.167, bm25 0.165.
- Local ICL: 150 summaries in 69 s (about 0.46 s per bill).
- Fine-tuned (40-step trials): 124-239 s to generate 50 summaries (about 2.5-4.8 s per bill); 2,016 s GPU in all.

## Pilot (`billsum_pilot/`, N=200, tfidf, generation batch 32)
Progress is in `billsum_pilot/chain.log`. State at the first sync (about 17:45 UTC): ICL tuning done (k=3,
ROUGE-L 0.327 on 200 bills); fine-tuning trial lr 5e-5 done (ROUGE-L 0.392 at step 200), four trials running.

## If the server stops
Finished steps are safe (persistent disk). **A fine-tuning run that is interrupted during tuning starts that
tuning step again**: trials are written to `tune.jsonl` and `frozen_arms.json` only after all five. Resume: skip
the `step` blocks whose result already exists (`icl_tune`: arm in `frozen_arms.json`).
