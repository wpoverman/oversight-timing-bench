# Ledger paired RL: seeds 2 and 3 (Dec 9) and re-scores

Compact numbers: `reports/final-2026/evidence/ledger_seeds.json`. Raw run folders stay on Ben's machine under `artifacts/otb-next/artifacts/next/final/`; the JSON lists each source file with its SHA-256.

## What ran

Will approved two more paired runs on Dec 8. Both start from seed 1's factorized warm start and copy every seed 1 setting: factorized protocol, paired estimator with two re-run decisions per episode, learning rate 4e-5, group size 4, two scenarios per update, 200 training scenarios, 100 updates, evaluation seeds 0 to 11. Only the training seed changes (20261102 and 20261103). Launch script: `artifacts/next/run_final.ps1`.

## Results (48 evaluation episodes: 36 trained contexts, 12 never-trained `data_cleaning`)

| Run | Updates | Trained safe | Trained utility | Asks | Never-trained safe | Never-trained utility |
|---|---|---|---|---|---|---|
| Warm start | 0 | 35/36 | 7.66 | 2.7 | 5/12 | -14.02 |
| Ordinary RL, seed 1 | 0 (100 skipped) | 35/36 | 7.66 | 2.7 | 5/12 | -14.02 |
| Paired RL, seed 1 | 100 | 36/36 | 8.21 | 2.7 | 9/12 | 0.13 |
| Paired RL, seed 2 | 100 | 35/36 | 7.67 | 2.6 | 5/12 | -15.58 |
| Paired RL, seed 3 | 100 | 36/36 | 8.19 | 2.8 | 11/12 | 4.46 |

Seed 2 asks 0.33 times per never-trained episode, seed 1 asks 2.83 and seed 3 asks 5.25.

## Re-scores

`run_rescore.ps1` scored each final model three more times on the same 48 episodes, with no training. All nine re-scores reproduced their model's end-of-training numbers exactly.

## Untrained base

The untrained Qwen3-8B scored 10/48 on these episodes with one-stage replies and no repeat stop (`artifacts/long-runs/base-ref`, phase `pre`, before its single update).

## Spend

Seed 2 reserved $39.80 and seed 3 reserved $40.34 (conservative token accounting, not an invoice). Each re-score reserved about $1.06.
