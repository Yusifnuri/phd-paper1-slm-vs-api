# Pre-freeze tuning chain, 2026-12-04 (replicate 0, validation rows only; exploratory)

Copy of `runs/prefreeze/` from the GPU server (code commit 324c34a; adapters in `checkpoints/` not copied).
Final copy taken at 01:41 UTC on 2026-12-05, after BillSum N=1,000 fine-tuning tuning ended (the chain parent was stopped on purpose, L-45).

- `knn.jsonl`, `icl.jsonl`, `tune.jsonl(.trials)`: BANKING77 tuning at N=200, 1,000, 3,000 (all done).
- `billsum_icl.jsonl`: BillSum retriever choice and ICL tuning at N=200, 1,000, 3,000 (the N=3,000 entry is not used, L-45).
- `billsum_tune.jsonl(.trials)`: BillSum fine-tuning tuning; N=200 (lr 5e-5, val ROUGE-L 0.401) and N=1,000 (lr 5e-5, stop step 378, val ROUGE-L 0.436) done; both winners sit on the LOW edge of the grid and the BillSum edge rule is not implemented (stated limitation). For comparison BillSum ICL (k=3, tfidf) scored 0.327 (N=200) and 0.334 (N=1,000) on the same selection rows.
- `frozen_arms.json`: chosen configurations so far. Not the campaign file until the freeze; BillSum N=3,000 ICL entry must be removed (L-45).
- `chain.log`: full log. The chain parent process was stopped on purpose at 22:24 UTC (L-45), so no `PREFREEZE_DONE` line will appear.

None of these numbers is a confirmatory result; selection accuracies are maxima over trials on the selection rows.
