# Pre-freeze tuning chain, 2026-12-04 (replicate 0, validation rows only; exploratory)

Copy of `runs/prefreeze/` from the GPU server (code commit 324c34a; adapters in `checkpoints/` not copied).
Snapshot taken while BillSum N=1,000 fine-tuning tuning was still running; copy again when it ends.

- `knn.jsonl`, `icl.jsonl`, `tune.jsonl(.trials)`: BANKING77 tuning at N=200, 1,000, 3,000 (all done).
- `billsum_icl.jsonl`: BillSum retriever choice and ICL tuning at N=200, 1,000, 3,000 (the N=3,000 entry is not used, L-45).
- `billsum_tune.jsonl(.trials)`: BillSum fine-tuning tuning; N=200 done (lr 5e-5, val ROUGE-L 0.401, grid edge low), N=1,000 running.
- `frozen_arms.json`: chosen configurations so far. Not the campaign file until the freeze; BillSum N=3,000 ICL entry must be removed (L-45).
- `chain.log`: full log. The chain parent process was stopped on purpose at 22:24 UTC (L-45), so no `PREFREEZE_DONE` line will appear.

None of these numbers is a confirmatory result; selection accuracies are maxima over trials on the selection rows.
