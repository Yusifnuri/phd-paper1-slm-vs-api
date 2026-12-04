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

## Pilot results (finished 19:41 UTC; validation rows only, one tuning replicate and two finals)

| Step | Fine-tuned | Local ICL (tfidf) |
|---|---|---|
| Tuning, replicate 0, 200 bills | lr 4e-4, stop step 40, ROUGE-L 0.406 (5 trials: .392 / .378 / .382 / .406 / .377 for lr 5e-5 .. 8e-4; no edge) | k=3 (upper edge, cannot extend), 0.327 |
| Replicate 1, 300 bills | 0.365 | 0.323 |
| Replicate 2, 300 bills | 0.394 | 0.323 |
| Paired difference FT - ICL | r1 +4.25 points (item SD 0.21), r2 +7.10 points (item SD 0.17) | |
| Summary length / gold (median tokens) | 0.34 (r1), 0.96 (r2); hit the 1,024 cap 6 and 23 times | 1.32, 1.35; never |
| Unparseable | 0, 0 | 0, 0 |

Both arms used the same pool and the same 300 bills within a replicate.

**Reading, with limits.**
- The SD of the paired mean difference across replicates is 2.0 ROUGE-L points. It rests on **two replicates (1 degree of freedom)** and is very uncertain; the plan assumed 0.2-0.8. If it were near 2 points, BillSum's minimal detectable gap would be far above the stated 0.6-2.1.
- Fine-tuned summary length changes strongly between replicates (median 0.34 vs 0.96 of the gold length) with the same frozen arm; the cause is not investigated.
- ROUGE-L only; no quality claim. Nothing here is evidence for H3 (no API arm).

**Timing (measured).** Fine-tuning tuning step at N=200: 6,060 GPU-s (1.7 h). Fine-tuned generation: 624-727 s per 200 bills in tuning, 726 and 1,142 s per 300 bills in the finals (about 2.4-3.8 s per bill, batch 32, barely faster than batch 8). Local ICL generation: 127-128 s per 300 bills (0.43 s per bill, vLLM).

## vLLM generation engine (2026-12-04, code `4942432`; L-44), validation rows only

**Engine comparison** (`vllm_engine/engines/*.json`, saved BillSum adapters of the pilot, greedy decoding): ROUGE-L
HF -> vLLM 0.416 -> 0.434 (50 bills, adapter seed 102) and 0.364 -> 0.363 (100 bills, seed 101); identical summaries
42% and 69%; generation 220 s -> 13 s and 299 s -> 16 s (vLLM load 56-88 s on top). Not byte-identical, equal on
average.

**Full run with `--gen-engine vllm`** (`vllm_engine/billsum_vllm/`, N=200, five learning rates, then two finals of 300 bills):
- Tuning: ROUGE-L 0.3886 / 0.3758 / 0.3847 / 0.3870 / 0.3862 for lr 5e-5 .. 8e-4 (range 1.3 points, the winner is within noise);
  frozen lr 5e-5, stop step 200, **on the low edge** (BillSum edge extension is not implemented; reported). GPU 2,845 s
  against 6,060 s with Hugging Face generation; generation per trial 21-26 s against 624-727 s.
- Finals: ROUGE-L 0.408 (replicate 1) and 0.401 (replicate 2), 79 s each including the engine load; summaries
  hit the 1,024 cap 8 and 9 times, median length 0.69 and 0.82 of gold. These use a different frozen arm than the
  Hugging Face pilot (lr 5e-5, 200 steps instead of 4e-4, 40 steps), so the two sets of numbers are not comparable.
- The two replicates differ by 0.8 points (two replicates only). The ICL finals of the pilot (0.323) were scored on the
  same bills with another retriever setting; no paired contrast was computed.

Scripts: `scripts/billsum_vllm.sh`, `scripts/gpu_prefreeze.sh` (the pre-freeze tuning chain, resumable).

