# API stage A, 2026-12-07 (exploratory; validation rows only, test split not read)

BANKING77, N=200 (stratified pool, replicate 0), retrieval ICL with k=8, synchronous calls, run by the
researcher with `bash scripts/api_stage_a.sh`. The 200 validation rows and the pool (hash 3522ede0...) are
those of the local N=200 arms (results/prefreeze-2026-12-04/). Raw responses stay in `runs/api_smoke/` (not in git).

| | gpt-6-luna | claude-haiku-5-5 |
|---|---|---|
| accuracy, 200 items | 0.850 | 0.815 |
| unparseable | 0 | 0 |
| mean input / output tokens | 706 / 8.1 | 1,177 / 10.3 |
| cost of the 220 calls (list price, sync) | USD 0.016 | USD 0.027 |
| identical answers, first 20 items run twice | 20/20 | 19/20 |
| reasoning | reported reasoning tokens 0 | thinking disabled in the request |
| answers cut at the output cap | 0 | 1 (label parsed correctly) |
| temperature | not sent | not sent |

Local arms on the same 200 rows: LoRA 0.790, Qwen retrieval ICL 0.805, kNN 0.670. These local values were
selected on these rows (best of a grid), the API k was not tuned, and one pool of 200 items cannot separate
differences of a few points. No conclusion is drawn from this table.

Not done: temperature=0 acceptance test, 10% repeat x2 for the flip rate, tuning of k (S3).
