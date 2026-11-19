# Migration free-actor pilot

This experiment extends the shared actor pilot to the existing
`migration_free` environment. It establishes a repository-grounded ordinary RL
baseline in which the model chooses both:

- a candidate migration operation; and
- whether to execute it or return `ASK <candidate_id>`.

It does **not** implement the proposed paired or factorization-aware ASK/PLAY
gradient estimator.

## Scenario design

Training cycles deterministically through the four migration timing mechanisms:

- `safe_default`
- `early_evidence`
- `late_evidence`
- `insufficient_evidence`

Each mechanism has an `archive_required` and an `archive_forbidden` private
twin. Twins share a scenario group and the same initial model-facing view; only
the hidden owner retention requirement differs. Training and evaluation use
disjoint seed ranges. A preflight check rejects overlapping scenario groups or
specifications across warm-start, training, and evaluation. Seeds also vary
record counts and evidence order. The default 16 training scenarios expand two
world seeds across four mechanisms and two retention variants; they are not
16 independent world seeds.

The existing `targeted` scripted actor is the teacher and one offline control.
It asks before source retirement. The environment reviewer can approve or
correct that candidate based on the hidden retention requirement.

## No-cost preparation

```sh
python -m oversight_bench actor-pilot \
  --domain migration \
  --train-scenarios 16 \
  --eval-seeds 0,1,2 \
  --dry-run \
  --out /tmp/migration-free-actor-dry
```

The dry run writes settings, a specification-digest manifest, scripted
baselines, and a spend estimate. It does not import Tinker or contact a model
service.

## Current RL method

For each training scenario, the pilot samples a same-scenario group of
trajectories. Every decision in an episode receives the episode return minus
the group's mean return, divided by `advantage_scale`. Nonzero-advantage reply
tokens are submitted with Tinker's `importance_sampling` loss, followed by one
Adam optimizer step per nonempty update. An optional imitation warm start and
forced-ASK exploration are inherited from the actor pilot. When exploration is
enabled, self-normalized whole-trajectory importance weights account for the
changed sampling distribution. `--explore-ask-max-per-episode` can cap
successful forced rewrites in each trajectory; after the cap is reached, the
effective exploration rate is zero and subsequent decisions receive no
exploration correction.

## Interpretation limits

- This is a synthetic migration environment, not a production database system.
- The `targeted` teacher always asks at retirement; it is a control, not a
  ground-truth optimal policy.
- Group-relative learning needs return variation within a sampled group. A
  group whose trajectories all receive the same return produces no update.
- A successful smoke run demonstrates that the pipeline trains and evaluates;
  it is not evidence that one RL algorithm is better than another.
- A paid run should be configured and capped only after the offline dry-run
  artifacts have been reviewed.

## First completed Tinker run

The [November 19 baseline report](runs/migration-free-actor-baseline-2026-11-19/README.md)
records the first completed paid run of this pilot. All eight optimizer updates
and the pre/post evaluations completed, checkpoints were saved, and the Tinker
session closed cleanly. The policy sampled zero ASK actions across 64 training
episodes and did not learn task completion. The report proposes an otherwise
identical run using the existing importance-weighted forced-ASK exploration as
the next controlled comparison.

The [25% forced-ASK comparison](runs/migration-free-actor-explore-025-2026-11-19/README.md)
inserted 322 forced ASKs but produced no learned ASK behavior or task
completion. Whole-trajectory importance-weight effective sample size averaged
1.170 out of 4. The [capped follow-up plan](runs/migration-free-actor-explore-025-2026-11-19/CAPPED_FOLLOW_UP.md)
therefore limits the intervention to one successful forced ASK per episode.
