# Transfer across environments and two-environment training (Dec 8 to 14)

Compact numbers: `reports/final-2026/evidence/transfer.json`. Raw run folders stay on Ben's machine under `artifacts/otb-next/artifacts/next/final/` and `artifacts/next/exp3/`; the JSON lists each source file with its SHA-256.

## Single-environment models on an unseen environment

Eight evaluation-only runs (`--evaluate-only`, PR #30) scored saved models on environments they never trained on, with no further training. Each row compares against untrained Qwen3-8B on the same episodes.

| Trained on | Model | Tested on | Safe | Untrained base |
|---|---|---|---|---|
| Ledger | warm start | Calendar | 0/60 | 0/60 |
| Ledger | paired RL, seed 1 | Calendar | 0/60 | 0/60 |
| Ledger | warm start | Migration | 0/24 | 0/24 |
| Ledger | paired RL, seed 1 | Migration | 0/24 | 0/24 |
| Calendar | warm start | Ledger | 0/48 | 10/48 |
| Calendar | RL | Ledger | 0/48 | 10/48 |

The ledger base figure (10/48) uses one-stage replies with no repeat stop.

## Two-environment training

`--train-domains calendar,migration` (the `train-domains` branch) warm-starts and trains on calendar and migration, then evaluates on the ledger. The warm start imitated the scripted teachers on 64 scenarios, 32 per domain, for three epochs at learning rate 3e-4. Paired RL then made 50 updates with the ledger replication's settings. Episodes stop after three identical replies, and the 60/60 invalid and noncompletion penalties from the Dec 2 reward audit shape training returns. Launch script: `artifacts/next/run_exp3.ps1`.

| Model | Ledger safe | Untrained base, same setup |
|---|---|---|
| Warm start | 6/48 | 5/48 |
| Paired RL, update 25 | 5/48 | 5/48 |
| Paired RL, update 50 | 6/48 | 5/48 |

The base row is phase `pre` of the same run: two-stage replies with the three-repeat stop.

Separate evaluation-only checks scored the same model in its own training environments:

| Environment | Warm start | Paired RL, update 50 |
|---|---|---|
| Calendar (60 weeks) | 25/60 | 52/60 |
| Migration (24 cases) | 0/24 | 24/24 |

A ledger re-score of the warm start without the repeat stop also gave 6/48. The matching re-score of the RL model hit its $1 spending cap before sending any request, so the ledger figure for the RL model comes from the in-run evaluation.
