# GPU checks of 2026-11-28 (L-42), validation rows only, exploratory

Code `792322d`, H200 NVL, BANKING77, Qwen3-4B-Instruct-2507. No test row was read. Script: `scripts/gpu_checks.sh`
(resumable: frozen arms and finished repeat sets are skipped). The server shut down during the N=1,000 tuning
(about 15:0x-15:1x UTC); that step was rerun from the start on the same commit after the restart.

| Step | Result |
|---|---|
| kNN tuning, N=200 stratified | k=1, validation accuracy 0.670 (200 selection rows) |
| Local ICL tuning, N=200 | k=8, 0.805 (200 selection rows) |
| Fine-tuning, N=200 | lr 2e-4, stop step 160, 0.755 (200 selection rows) |
| Fine-tuning, N=1,000 | lr 4e-4, stop step 630 (end of schedule), 0.881 (selection rows); not a grid edge |
| 3 identical runs, N=200 | 0.780 / 0.770 / 0.779; SD 0.55 points |
| 3 identical runs, N=1,000 | 0.869 / 0.856 / 0.860; SD 0.67 points |
| `run_final dry-run` on real data (replicate 1, N=200) | kNN 0.730, local ICL 0.788, fine-tuned 0.780: all passed the gates and wrote records |

The fine-tuned dry run reproduces the accuracy of the training run of the same adapter (0.780). The
`git_commit` inside `dry/final_runs.jsonl` is the commit of the throw-away repository of each dry run, not the
code commit. Selection accuracies are optimistic; nothing here is evidence for H1-H4.

Adapters, predictions and logs stay on the server under `~/vault/Defaukt/paper1/code-792322d.../runs/`.
