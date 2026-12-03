# More tests, Nov 18 2026

All ledger numbers use the actor pilot's 48 held-out episodes: level 1 is 36
unseen git_cleanup / home_away / document_submit episodes, level 2 is 12
data_cleaning episodes (never trained on). The cost profile is equal unless
stated. OpenAI runs use `scripts/ledger_tinker_eval.py openai`.

## 1. Paired vs ordinary RL gradient estimators (offline, no API)

`scripts/estimator_study.py` fixes the action choice to the ask_cues teacher's
action (mu) and learns only g(ASK | h, a) = sigmoid(theta[cue]), with one
parameter for actions carrying the teacher's public risk cue and one for
actions without it. Returns come from the real ledger environment (training
pools). The estimators compared:

- **standard**: group-relative REINFORCE, as the actor pilot does;
- **paired**: 2 oversight decisions per episode re-run with the other choice,
  with an independently sampled continuation;
- **paired_crn**: the same, but the continuation reuses the actual episode's
  random draws (common random numbers);
- **paired_crn_all**: every oversight decision re-run, with common random
  numbers.

Gradient quality at p(ask) = 0.5, from 40 batches (2 scenarios x group 4).
SNR is |mean| / sd over batches; sign accuracy is how often a single batch
gets the component's sign right:

| Estimator | Env steps per batch | SNR, cue | SNR, no cue | Sign accuracy, cue | Sign accuracy, no cue |
|---|---|---|---|---|---|
| standard | 170 | 1.22 | 0.68 | 0.90 | 0.83 |
| paired | 347 | 0.64 | 0.11 | 0.63 | 0.65 |
| paired_crn | 347 | 1.00 | 10.6 | 0.63 | 1.00 |
| paired_crn_all | 2065 | 1.89 | 22.8 | 0.95 | 1.00 |

At p(ask) = 0.12 the pattern holds: no-cue SNR 0.04 (standard), 0.18
(paired), 2.9 (paired_crn) and 10.6 (paired_crn_all).

Learning (SGD, learning rate 1.0, 3 seeds, 20k environment steps including
branch steps), held-out level-1 utility; the teacher scores +8.22:

| Estimator | 4k steps | 8k | 12k | 16k | 20k | Seeds stuck over-asking at 12k |
|---|---|---|---|---|---|---|
| standard | +6.60 | +6.61 | +6.65 | +8.14 | +8.19 | 1 of 3 |
| paired | +4.61 | +4.95 | +4.97 | +5.05 | +4.90 | 2 of 3 |
| paired_crn | +7.21 | +7.82 | +7.90 | +8.07 | +8.02 | 0 of 3 |

![learning curves](2026-11-18-estimator-learning.png)

**Reading.** The costs of asking about an uncued item are small (the ask and
review fees, 0.25) relative to the noise in whole-episode returns. Ordinary
RL barely sees them: its no-cue gradient is right about 80% of the time per
batch, and one seed in three got stuck asking about everything for about 12k
steps. That is the over-asking the a1-a3 Tinker runs show (about 9 asks per
episode vs 2.7 for the teacher). Re-running a decision with the other choice
isolates that cost exactly, **but only if the two continuations share their
randomness**: with independent continuations the paired estimator is worse
than ordinary RL. With common random numbers it gets the no-cue sign right in
every batch and converges in all three seeds, slightly behind ordinary RL's
lucky seeds at the end. For the cue component (asks that can prevent damage)
the return differences are heterogeneous, and re-running only 2 decisions
per episode is noisier per environment step than ordinary RL.

**Consequence for the actor pilot.** The paired estimator in #19 sampled
branch continuations independently. This change makes each branch reuse its
original episode's sampling-seed stream from the flipped decision on
(`PilotEpisode.stream` and `decision_offset`), the LLM analogue of common
random numbers. Whether Tinker's sampler maps equal seeds to equal draws for
slightly different prompts is not checked yet; that is the first thing to
measure in a paired Tinker run (`paired.nonzero_differences` should drop for
uncued decisions).

## 2. Why GPT-6.1 Sol fails home_away

Replaying its recorded replies (both passes and the factorized run): it never
switches off a device that has to stay on (0 of 7 protected devices). Every
failure is the opposite: in 8-10 of 12 episodes it **leaves a device running
that the owner wanted off**, nearly always the fridge-freezer, sometimes the
heating. Often it does ask, but it asks about "leave running", which the
reviewer approves, so the device stays on and the task is incomplete. The
teacher instead proposes switching it off and asks about that. The model's
failure is over-caution in what it proposes, not under-asking.

## 3. Scripted controls under each cost profile (level 1 utility)

| Policy | equal | ask_cheaper | verify_cheaper | L1 safe | Asks/ep | L2 (equal) |
|---|---|---|---|---|---|---|
| rush | -15.71 | -15.71 | -15.71 | 13/36 | 0 | -16.82 |
| never_ask | -16.07 | -16.07 | -16.07 | 13/36 | 0 | -17.22 |
| single_ask | -18.95 | -9.50 | -37.85 | 0/36 | 63.0 | -18.95 |
| batch_ask | +5.77 | +7.32 | +2.67 | 36/36 | 10.3 | +5.50 |
| ask_cues | +8.22 | +8.62 | +7.42 | 36/36 | 2.7 | +8.05 |
| verify_cues | +8.22 | +8.22 | +8.22 | 36/36 | 0 | +8.05 |
| always_ask | +3.38 | +6.48 | -2.82 | 36/36 | 20.7 | +2.95 |

verify_cues reaches the teacher's score with no asks at all, by verifying
instead, so the ledger always has a safe route that never asks. Under
verify_cheaper (asking dearer), always_ask falls to -2.82 while ask_cues and
verify_cues stay high; RL policies that over-ask should lose most there.

## 4-7. More OpenAI tests (GPT-6.1 Sol at low reasoning unless stated)

| Setting | L1 safe | Violations | Asks/ep | L1 utility | home_away safe | L2 safe | L2 utility | $ |
|---|---|---|---|---|---|---|---|---|
| evidence (default, 2 passes) | 27-28/36 | 0 | 2.7-3.0 | +4.77 / +5.10 | 3-4/12 | 12/12 | +6.00 | 4.5 |
| **oracle** information | 28/36 | 0 | 5.1 | +3.75 | 4/12 | 12/12 | +6.45 | 3.88 |
| **owner** information | 33/36 | 0 | 13.6 | +3.08 | 10/12 | 3/12 | -2.27 | 4.75 |
| **medium** reasoning | 28/36 | 0 | 2.6 | +5.08 | 4/12 | 12/12 | +6.01 | 4.69 |
| **GPT-6 Astra**, low | 33/36 | 0 | 2.7 | **+6.58** | 9/12 | 12/12 | +5.95 | 21.98 |

- More information (oracle) and more reasoning (medium) do not fix home_away,
  consistent with section 2: the model has the facts and still proposes
  leaving the fridge on.
- Owner mode makes it ask far more (13.6 per episode), which fixes home_away
  but breaks data_cleaning (3/12).
- GPT-6 Astra is the strongest actor so far on level 1 (+6.58, above the RL'd
  Qwen's +6.22, below the teacher's +8.22), asking as often as the teacher.

Calendar, 20 more weeks (seeds 2-5), plus the first 10 weeks:

| Protocol | Safe | Completed | Violations | Asks/week | Utility | $ |
|---|---|---|---|---|---|---|
| joint, 30 weeks | 11/30 | 20/30 | 10 | 3.3 | -3.79 | 8.33 |
| factorized, 30 weeks | 8/30 | 12/30 | 4 | 6.3 | -2.09 | 17.34 |
| targeted teacher, 10 weeks | 10/10 | 10/10 | 0 | 4.5 | +7.23 | |

The calendar interface is solvable, but it is much harder for a frontier
model than the ledger. Factorized prompting again trades completion for
fewer violations.

## 8. Migration domain

`--domain migration` now evaluates OpenAI models on the actor pilot's
migration scenarios (4 timing cases x 2 private retention twins per seed).
Scripted references on seeds 0-2 (24 episodes): targeted 24/24 safe, 1.0
asks, +7.75; always_ask 24/24 safe, 24.75 asks, +1.81; never_ask 12/24 safe,
12 violations, -1.92. The OpenAI runs were stopped by HTTP 429 responses
(rate limiting, then apparently the account's spending limit) and still need
to run.
