# Migration warm-start smoke plan

## Goal

Before another RL comparison, demonstrate that the Qwen3-8B migration policy can
complete at least one held-out task after scripted imitation. Neither November
19 training run sampled a completion, so a non-completion penalty alone would
be constant across every trajectory in a group and would not create relative
learning signal.

This is a warm-start-only smoke test: `train_scenarios=0`. It does not run RL or
test ASK exploration.

## No-cost configuration comparison

| Warm-start scenarios | Epochs | Learning rate | Training tokens estimated | Total estimated usage |
|---:|---:|---:|---:|---:|
| 16 | 2 | 1e-4 | 828,192 | $0.61 |
| 32 | 3 | 3e-4 | 2,491,422 | $1.34 |
| **48** | **3** | **3e-4** | **3,726,930** | **$1.88** |

The 48-scenario option is recommended because it covers six independent
synthetic seeds, all four timing mechanisms, and both private-retention variants.
It contains 1,188 decision demonstrations per epoch. The successful calendar
warm start used the same 48-scenario, 3-epoch, 3e-4 scale; that is a useful
precedent, not evidence that migration will behave identically.

## Frozen coverage

| Dimension | Coverage |
|---|---|
| Warm-start seeds | 5000–5005 |
| Timing cases | 12 each: safe default, early evidence, late evidence, insufficient evidence |
| Private variants | 24 archive-required, 24 archive-forbidden |
| Held-out evaluation | Seeds 0–2; 24 episodes |
| RL scenarios | 0 |
| Invalid penalty | 60 |
| Non-completion penalty | 60 |
| Code-side spend maximum | $3 |

Warm-start and evaluation scenarios are disjoint. The frozen evaluation digest
is `0c178e84e94ceee069a6aaa4aa0120e98a8fae6cbe254ace56db14fde9f9f89b`.

## Prepared command

```bash
python -B -m oversight_bench actor-pilot \
  --domain migration \
  --train-scenarios 0 \
  --warm-start-scenarios 48 \
  --warm-start-epochs 3 \
  --warm-start-learning-rate 3e-4 \
  --eval-seeds 0,1,2 \
  --invalid-penalty 60 \
  --non-completion-penalty 60 \
  --seed 20261019 \
  --max-estimated-usd 3 \
  --out artifacts/training-runs/migration-warm-48x3
```

The final dry run completed with `tinker_called=false` and an estimated $1.88
under the $3 guard. The estimate excludes checkpoint storage, service retries,
and billing adjustments.

## Go/no-go criteria

Proceed to RL only if all of the following hold:

1. The warm-start run completes, closes its Tinker session, and saves the final
   training state.
2. The post-warm-start greedy evaluation has at least one functional completion
   on the 24 held-out cases.
3. The post-warm-start evaluation has no malformed/stopped episodes.
4. Full episode traces and usage are preserved with checksums.

If functional completion remains 0/24, stop. Increase or revise imitation before
changing ASK exploration or the RL estimator.

## Follow-up after a successful smoke test

Use the same saved warm-start checkpoint for two separate runs:

1. ordinary RL with no forced ASK exploration; and
2. cap-one forced ASK exploration.

Both should use the 60/60 reward gate and otherwise identical manifests,
learning rates, seeds, and evaluation. This isolates the exploration change.

## Recorded attempt and current readiness

The first live attempt on December 3 failed before service creation with
`APITimeoutError`: the Tinker hostname did not resolve. The failure summary
records zero optimizer steps, zero warm-start steps, no checkpoints, and $0 of
reserved estimated usage. This consolidation includes the stored-credential
support from PR #22; the duplicate implementation in PR #26 is unnecessary.
No new live warm start has been run during consolidation.

The one-completion threshold above is only a smoke test. Before a longer RL
comparison, establish reliable valid completion across the timing and retention
strata on a declared development set. Keep evaluation utility separate from
training penalties. Do not copy credentials into settings or reports.
