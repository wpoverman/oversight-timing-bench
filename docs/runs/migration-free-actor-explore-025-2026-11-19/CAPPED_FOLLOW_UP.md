# Capped forced-ASK follow-up

## Motivation

The 25% per-decision exploration run inserted 322 forced ASKs across 64
episodes, or 5.031 per episode on average. Its whole-trajectory importance-
weight effective sample size averaged only 1.170 out of 4. The final greedy
policy still produced zero ASKs and zero task completions.

The next implementation keeps the 25% opportunity rate but permits at most one
successful forced rewrite in each episode. Once an episode reaches the cap, its
effective exploration rate becomes zero for all later decisions. The logged
importance ratio at each decision uses the rate that was actually active for
that episode state.

This changes the exploration intervention, not the RL loss.

## Frozen comparison

| Setting | Uncapped run | Capped proposal |
|---|---:|---:|
| Base model | Qwen3-8B | Qwen3-8B |
| Training scenarios | 16 | 16 |
| Episodes per scenario | 4 | 4 |
| Total training episodes | 64 | 64 |
| Evaluation seeds | 0, 1, 2 | 0, 1, 2 |
| Learning rate | 1e-5 | 1e-5 |
| Warm start | None | None |
| Forced ASK opportunity rate | 0.25 | 0.25 |
| Forced ASK cap | None | **1 per episode** |
| Maximum possible forced ASKs | Unbounded by episode | 64 |

## Implementation and offline validation

- `PilotConfig.explore_ask_max_per_episode` is optional and preserves uncapped
  behavior by default.
- The CLI exposes `--explore-ask-max-per-episode`.
- Invalid zero, negative, non-integer, and boolean caps are rejected.
- A deterministic fake-sampler test verifies exactly one successful forced ASK
  per episode and zero exploration correction on all later decisions.
- All 30 actor-pilot tests pass; Ruff checking and formatting pass.
- The no-cost dry run completed with `tinker_called: false` and a $1.30 estimate
  under the $2 code-side maximum.

## Prepared command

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
  --explore-ask-max-per-episode 1 \
  --learning-rate 1e-5 \
  --seed 20261019 \
  --max-estimated-usd 2.0 \
  --out artifacts/training-runs/migration-free-actor-explore-025-cap1
```

## Evaluation questions

1. Does the intervention produce no more than one forced ASK in every episode?
2. Does effective sample size improve materially over 1.170 out of 4?
3. Does the model produce any naturally sampled training ASK or greedy
   evaluation ASK?
4. Does it improve task completion, violations, or utility relative to both
   the no-exploration and uncapped endpoints?
5. Are any changes consistent across paired evaluation instances rather than
   driven by one mechanism?

## Interpretation boundary

One additional run would remain a single-seed ablation, not a learning curve.
If the capped intervention improves weight balance but still produces no learned
ASK behavior, the next separate experiment should test a small imitation warm
start or reconsider the exploration distribution rather than silently combining
both interventions.

