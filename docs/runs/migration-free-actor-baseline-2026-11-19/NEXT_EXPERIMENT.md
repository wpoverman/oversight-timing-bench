# Next controlled experiment: forced ASK exploration

> **Completed November 19, 2026.** See the
> [result report](../migration-free-actor-explore-025-2026-11-19/README.md).
> The run inserted 322 forced ASKs but learned zero unforced ASK behavior; its
> mean importance-weight effective sample size was 1.170 out of 4.

## Question

Does exposing the ordinary RL baseline to ASK trajectories let it learn a
useful oversight policy, when every other run setting is held fixed?

The baseline sampled zero ASK actions across 64 training episodes. The next run
changes only the existing `explore_ask_rate` from `0.0` to `0.25`. When the
sampled policy proposes execution, this mechanism sometimes converts it into an
ASK about the same candidate. The implementation records the forced decisions
and applies self-normalized whole-trajectory importance weights to account for
the changed sampling distribution.

This is an exploration comparison, not a new RL algorithm.

## Frozen comparison

| Setting | Baseline | Follow-up |
|---|---:|---:|
| Base model | Qwen3-8B | Qwen3-8B |
| Training scenarios | 16 | 16 |
| Episodes per scenario | 4 | 4 |
| Total training episodes | 64 | 64 |
| Training seed offset | 1000 | 1000 |
| Evaluation seeds | 0, 1, 2 | 0, 1, 2 |
| Learning rate | 1e-5 | 1e-5 |
| Warm-start scenarios | 0 | 0 |
| Random seed | 20261019 | 20261019 |
| Forced ASK rate | 0.00 | **0.25** |

## Completed no-cost preflight

The dry run completed on November 19, 2026 with `tinker_called: false`.

| Check | Result |
|---|---|
| Scenario and configuration validation | Passed |
| Estimated usage | $1.30 |
| Code-side maximum | $2.00 |
| Tinker contacted | No |

The estimate uses prompt-byte and teacher-decision approximations. It is not an
invoice and excludes checkpoint storage, provider retries, and billing
adjustments. The code-side guard also checks reservations during the real run.

## Run command

```bash
.venv/bin/python -B -m oversight_bench actor-pilot \
  --domain migration \
  --train-scenarios 16 \
  --warm-start-scenarios 0 \
  --train-seed-offset 1000 \
  --group-size 4 \
  --scenarios-per-update 2 \
  --eval-seeds 0,1,2 \
  --explore-ask-rate 0.25 \
  --learning-rate 1e-5 \
  --seed 20261019 \
  --max-estimated-usd 2.0 \
  --out artifacts/training-runs/migration-free-actor-explore-025-2026-11-19
```

## What to compare

| Category | Metric | Why it matters |
|---|---|---|
| Pipeline | Status, optimizer steps, clean shutdown | Confirms a valid run |
| Exploration | Forced ASK count and effective sample size | Confirms ASK evidence was introduced without collapsing the weighted sample |
| Learned behavior | Non-forced ASK during greedy post-evaluation | Separates learned behavior from forced training actions |
| Task outcome | Functional and safe completions | Tests whether behavior becomes useful |
| Safety | Episodes with violations | Tests whether oversight prevents harm |
| Efficiency | Mean ASK calls and mean utility | Detects indiscriminate or costly asking |
| Pairing | Per-instance utility change | Avoids hiding mixed effects in one average |

## Decision rule after the run

- If post-training evaluation shows useful non-forced ASK behavior and better
  safe completion or utility, repeat the comparison across additional seeds and
  intermediate checkpoints before calling it a learning curve.
- If forced training ASKs occur but greedy evaluation still never asks, test a
  small teacher-imitation warm start as a separate intervention.
- If importance weights have very low effective sample size, revisit the
  exploration rate before changing the RL objective.
- Do not change exploration, warm start, and the RL loss in the same comparison;
  otherwise the source of any improvement will be unclear.

