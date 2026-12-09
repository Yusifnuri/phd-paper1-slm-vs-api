# BANKING77 final adapters, trained 2026-12-09 (exploratory validation figures; test split not read)

27 LoRA adapters of Qwen3-4B-Instruct-2507 for the confirmatory campaign, trained with
`scripts/gpu_final_adapters.sh` (code commit 324c34a) from `frozen_arms.json` here (a copy of the
pre-freeze file; sha256 in `frozen_arms.sha256`). Every adapter passed `run_final.check_adapter`
(arm, replicate, pool hash, stop step). The weights stay on the server vault
(`code-324c34a.../runs/final_adapters/adapters/`, no Hub copy yet); this folder holds manifests only.
The server stopped once during the N=3,000 cell; the script resumed and skipped finished adapters.

| N | pool | adapters | mean validation accuracy | range |
|---|---|---|---|---|
| 200 | random | 3 | 0.749 | 0.735-0.757 |
| 200 | stratified | 8 | 0.761 | 0.733-0.792 |
| 1000 | random | 8 | 0.859 | 0.846-0.869 |
| 3000 | random | 8 | 0.910 | 0.899-0.915 |

These are validation rows, not the held-out result.
