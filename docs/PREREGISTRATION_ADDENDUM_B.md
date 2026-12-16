# Pre-registration addendum B: the API arm (before tag `arms-B`)

Date: 2026-12-16. Pre-registration: OSF https://osf.io/pb8m3, tags `prereg-v1` and `arms-A`.

This addendum completes the API arm as section "How the tag treats the API arm (L-42)" allows. It records the
model id, SDK and prices, the sampling and reasoning settings, the k and retriever chosen on validation by
the frozen rule, and the API test-path code with its dry runs. No hypothesis, contrast, margin, replicate
count, comparator role or metric is changed. No held-out (test) item has been sent to the API.
Deviation 1 (Claude Haiku 5.5, the secondary comparator, is not run) is recorded in
`docs/PREREGISTRATION_DEVIATIONS.md` and is unchanged.

## 1. Model, SDK and prices

| Item | Value |
|---|---|
| Model id sent and returned | `gpt-6-luna` (returned `model` field on every response). The provider lists no dated snapshot: "Default snapshot: gpt-6-luna" is the only id (model page read 2026-12-16). |
| SDK | `openai` Python 3.57.0; endpoint `/v1/responses` through the Batch API (`completion_window` 24h) |
| Prices | $0.10 input / $0.50 output per 1M tokens, short context (up to 272K input tokens); Batch at 50%: $0.05 / $0.25. Read 2026-11-27 and re-read unchanged 2026-12-16 at https://developers.openai.com/api/docs/pricing (the page has no version or update date). |
| Service tier | `default` (as returned) |

## 2. Sampling and reasoning settings (label: reasoning-minimal, temperature 0)

- `reasoning.effort = "none"` (supported per the model page); every response returns it.
- `temperature = 0`: sent and accepted; every validation and dry-run response echoes `temperature: 0.0`.
  The provider does not promise deterministic output, so the arm is labelled "reasoning-minimal,
  temperature 0, not guaranteed deterministic".
- Output caps: 32 tokens (BANKING77), 1,024 tokens (BillSum, the cap of every arm). A truncated, empty,
  refused or errored answer is invalid and counted wrong (section 13).

## 3. k and retriever chosen on validation (frozen rule, section 7)

Rule: highest validation score, a tie goes to the smaller k, a grid-edge winner gets one extension.
Replicate 0 only. Retrievers: bge-small (`BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`) for
BANKING77, TF-IDF over the whole bill text for BillSum.

| Task | N | Grid | Validation score per k | Chosen k |
|---|---|---|---|---|
| BANKING77 (accuracy) | 200 | 4, 8, 16, 32, 64 | .835, .840, .865, **.870**, .865 | 32 |
| BANKING77 | 1,000 | 4 ... 64, +128 | .888, .896, .895, .894, **.900**, .898 (128) | 64 |
| BANKING77 | 3,000 | 4 ... 64 | .917, **.928**, .926, .928, .916 | 8 (tie with 32: smaller k) |
| BillSum (ROUGE-L F1) | 200 | 1, 2, 3 | .344, .354, **.363** | 3 |
| BillSum | 1,000 | 1, 2, 3 | .357, .368, **.372** | 3 |

- BillSum k=3 is the top of the grid. The grid stops at 3 because of bill length (L-36), so there is no
  extension. This was fixed before the validation runs.
- One BillSum validation item (`billsum-train-18359`, N=1,000, k=3) was refused twice by the provider
  (HTTP 400 `invalid_prompt`, "flagged as potentially violating our usage policy"). The same bill was answered
  at k=1 and k=2. By section 13 it is scored 0 (empty answer). k=3 is chosen with or without that item.
- Selection files (sha256): `results/final_api/validation/selection_banking77.json` 532fc9a4...7850,
  `results/final_api/validation/selection_billsum.json` bbab6d81...9ae8.

## 4. The configurations (39)

`results/final_api/frozen_arms.json` (sha256 d3d0d7ba...e9f4) and `results/final_api/final_configs.json`
(sha256 451ec62c...2e7c).

- **Retrieval ICL, 37 configurations:** the cells and replicates of the local arms. BANKING77 has R=8 at
  N=200 (stratified), 1,000 and 3,000, plus 3 random-pool replicates at N=200. BillSum has R=5 at N=200 and
  1,000. Every replicate uses the pool of the local arms of that replicate.
- **Zero-shot, 2 configurations (one per task):** the pre-registered arm table lists zero-shot for "2 SLMs,
  2 APIs". Zero-shot has no pool and nothing to tune. At temperature 0 a replicate would send the same
  prompts again, so each task has one run (replicate 1, for identity only). The prompt is the frozen task
  spec with no examples, byte-identical to the validation runner's (test
  `test_zero_shot_prompt_has_no_examples_and_equals_the_validation_runner`). Zero-shot is exploratory
  (section 10) and feeds the contamination report (section 9, item 7). It is not part of the five-contrast
  family.
- **Order:** replicate-major (section 8). Cost ceiling at batch prices: USD 15.50 (validation prompts
  scaled to the test size). The validation runs show the estimate is within 2% for BANKING77 and about 25%
  above the real token use for BillSum.

## 5. Test-path code and dry runs

- Code: `src/final/api_arm.py` and `scripts/api_final.sh`, with tests in `tests/final/test_api_arm.py`.
  - The held-out read goes through the same `final_eval` gate and ledger (`results/final/test_reads.jsonl`,
    family B, needs tags `prereg-v1`, `arms-A`, `arms-B`). There is one read per configuration. Prompts and
    batch state are kept so that a stop or reboot needs no second read.
  - The run refuses to start if code or configurations differ from tag `arms-B`.
  - A configuration starts only if its cost ceiling fits the budget.
  - Errored items are retried twice, then recorded invalid.
  - Predictions and summaries hold no score; scores are computed after the tag (L-48).
- Dry runs: real API, validation rows, 20 items each, in a temporary repository with the real gates. No
  held-out data. Summaries are in `results/final_api/validation/dry_runs.jsonl`.

| Configuration | Items | Invalid / request errors / truncated / refused | Validation score (20 items) | Cost |
|---|---|---|---|---|
| BillSum N=1,000 k=3 r1 (`1443a905`) | 20 | 0 / 0 / 0 / 0 | ROUGE-L .361 | $0.011 |
| BANKING77 N=1,000 k=64 r1 (`e25f15bf`) | 20 | 0 / 0 / 0 / 0 | accuracy .85 | $0.002 |
| BillSum zero-shot (`0cb0fb84`) | 20 | 0 / 0 / 0 / 0 | ROUGE-L .297 | $0.003 |
| BANKING77 zero-shot (`7b341bc5`) | 20 | 0 / 0 / 0 / 0 | accuracy .75 | $0.001 |

## 6. What this addendum does not change

Hypotheses H1-H4, the five-contrast family, margins, replicate counts of the confirmatory cells, the
comparator roles (GPT-6 Luna confirmatory; Haiku not run, deviation 1), metrics and the analysis plan.
