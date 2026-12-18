# Repeated feedback and fixed-state gate updates

**Latest completed comparison:** the missing uniform-coverage seeds and the
rollout-matched scalar learner are now complete. See the
[completed follow-up](2026-12-08-gate-diagnostics-protocol.md#6-completed-coverage-and-matched-scalar-follow-up)
and [updated final report](../../reports/final-2026/report.pdf), Section 5.4.
Paired stage-coverage LoRA averages −4.04 utility; a one-parameter frozen-model
control reaches −4.40 under matched episode/query counts, recovering about 94%
of the gain from initialization. The chronology below retains earlier pilots
and the separate, larger-data bias sweep.

The two planned diagnostics completed on Qwen3-8B. Shared future randomness
substantially reduced counterfactual feedback variance on this selected state
bank, but not at every work stage. A fixed logit calibration also made the model
more responsive to the same feedback. Neither result alone establishes an
end-to-end RL advantage.

The [protocol](2026-12-08-gate-diagnostics-protocol.md) specifies the state bank,
splits, probability mixture, gradient, and interpretation. Raw artifacts are
local under `work/gate-diagnostics-20261208/`; the final diagnostic is
`qwen-complete`. The 30 frozen states were retained across batching/resume changes,
as were completed repetitions and cached model scores. Resume costs are included
in the final token estimate. Serial/batched equivalence and resume accounting
have regression tests.

## Repeated counterfactual feedback

Each of 30 checkpoints received 32 ASK/PLAY contrasts with independent future
randomness and 32 with shared future randomness. Each branch retained its own
conditional gate probabilities. The fixed work proposer, reviewer, reward, and
model weights were identical across methods. This compares two ways to construct
paired feedback; it is not a comparison against ordinary RL updates.

| Work stage | States | Independent variance | Shared variance | Shared lower |
|---|---:|---:|---:|---:|
| Owner actions | 6 | 0.0681 | 0.0120 | 6/6 |
| Mapping | 6 | 117.5974 | 161.2474 | 3/6 |
| Inspection | 6 | 216.0095 | 4.5160 | 6/6 |
| Export construction | 6 | 214.6551 | 0.0010 | 6/6 |
| Commitment | 6 | 0.0053 | 0.0003 | 6/6 |
| Equal-weight state average | 30 | 109.6671 | 33.1554 | 27/30 |

Variance fell by 69.8% on average. Routine export contrasts illustrate the
mechanism: shared-draw mean ASK-minus-PLAY returns were between -0.250 and -0.258,
while independent future trajectories introduced much larger variation. Mapping
is a counterexample to a uniform improvement: its average variance increased.
These are conditional sample variances with 32 repetitions, not population
estimates or evidence that shared randomness must help every decision.
All six selected commitment-stage checkpoints were source-deletion decisions;
cutover is allowed by the selection stratum but was not sampled. Treat that row
as a cleanup result, not coverage of every irreversible decision type.

A post-hoc covariance check holds the shared samples' empirical branch marginals
fixed: independently re-pairing them would have expected average contrast
variance 128.7100 rather than 33.1554. For mapping alone these values are 205.636
and 161.247. Thus its higher variance against the separately sampled independent
arm partly reflects different finite sets of futures; it does not establish that
coupling increases mapping variance in general. Three mapping states do have
negative sample covariance. The reproducible observation is heterogeneous
benefit, with the strongest reduction on routine work.

There were 23,123 shared-branch and 23,068 independent-branch environment steps.
The split-replicate sign diagnostic left 11/30 reference signs uncertain. Its
remaining signs are estimates, not ground truth; noisy reference estimates can
themselves be wrong. We therefore do not present a headline direction-accuracy
claim. Four full-sample method-mean differences exceeded two estimated standard
errors, and none exceeded three; more repetitions would be needed for a precise
mean-agreement assessment, especially with rare large outcomes.

## Five updates with feedback held fixed

Fit on 15 states and inspect 15 development states. The calibration uses only
initial fitting-state model logits: center -7.2500, temperature 4.8563. Each arm
starts from the same raw model weights and receives five Adam updates at 1e-5
with the appropriate calibration/exploration chain rule. Each state's mean
shared-draw contrast is held fixed throughout.

| Gate | Fitting fixed-value gain | Development fixed-value gain |
|---|---:|---:|
| Original | +0.1563 | +0.1200 |
| Calibrated | +0.7769 | +0.6970 |

The gain is mean `(p_after - p_before) * frozen_contrast`, relative to each arm's
own starting policy. Calibration changes that starting policy and does not by
itself prove a better optimization method. These numbers are not episode returns.
The development instances did not provide gradients or calibration statistics;
one development public observation is identical to a fitting observation, and
this is not evidence of structural or cross-family generalization.

Both arms mostly raised ASK probabilities. For the calibrated gate, development
ASK probability increased from 0.5765 to 0.6534. Changes helped commitment and
some mapping decisions but also increased asking on routine work, with small
negative contributions there. This is movement toward avoiding costly mistakes,
not yet a learned selective consultation policy.

A post-hoc projection reinforces this caution. Fit a single additive raw-logit
shift to the fitting states' observed model changes, then apply it to the original
development logits. For the calibrated arm, a +2.1833 raw-logit shift gives
+0.6360 development fixed-value gain, versus +0.6970 for the actual model, with
probability RMSE 0.0145. This projection is not an independently trained baseline,
but it shows that most of this short-run gain is consistent with a global
increase in consultation. A proper scalar-bias learning baseline should accompany
any larger claim about learning selective oversight.

Estimated diagnostic token spend was $1.1911, including interrupted/resumed work;
checkpoint storage and provider-side retries are excluded.

## Conditional next pilot

These results motivate a small on-policy comparison from a common calibrated
initialization. Recompute feedback under each current policy, instead of reusing
the frozen contrasts. Use ordinary return-to-go policy gradients with a learned
ridge value baseline versus paired gradients with shared future uniforms. Both
use the correct exploration and calibration derivatives.

The pilot uses seed 20261209, fresh instance seeds 3301 (training) and 9401
(development), five updates per method, four episodes per update, and three
uniformly selected checkpoints per episode with `T/(K*batch)` weighting. Evaluate
before training and after update five, sampled and greedy. Start from the base
model plus the same fixed calibration, not either diagnostic's trained weights.
Keep rewards, work proposer, reviewer, and 5% exploration floor fixed.

This matches training episodes and updates, not simulator/model-token cost;
report both costs. One seed and eight development episodes cannot settle an
algorithm comparison. The local token estimate is $1.41; the live pilot has a
$4.80 estimated token ceiling, keeping the combined ceiling below $6.

Local controls on these fresh eight cases give 1/8 safe completions for never
asking (utility -23.775) and 4/8 for always asking (utility -15.150; four horizon
truncations). Separately, the existing public-evidence migration script completes
all six migration cases safely at +7.55 utility with two asks per episode. That
script sees full public working context and review history, richer than the
compact learned gate, so it is a solvability reference rather than a matched-input
competitor.

## Completed on-policy pilot

Both methods completed all five updates, with 20 training episodes and 60
nonzero sampled-checkpoint gradient coefficients each. Both started from the
same calibrated base model. The final eight-case development evaluation gives:

| Policy | Sampled utility | Sampled safe completion | Sampled asks/episode | Greedy utility | Greedy safe completion |
|---|---:|---:|---:|---:|---:|
| Before RL | -5.3500 | 4/8 | 14.625 | -14.2188 | 2/8 |
| Ordinary | -0.7438 | 6/8 | 16.000 | -19.6563 | 2/8 |
| Paired/shared | -3.6563 | 4/8 | 13.500 | -14.1250 | 2/8 |

Ordinary RL has the stronger sampled result in this pilot: utility improves by
4.6063 and two additional migration cases complete safely. Paired utility improves
by 1.6938 without increasing safe completions. Most of its utility gain comes
from one late-evidence case avoiding a destruction violation while still ending
with an incorrect destination and billing exports. Its lower asking rate should
therefore not be treated as unqualified efficiency improvement: one of its eight
sampled episodes finishes without achieving functional completion, whereas all
eight ordinary-RL sampled episodes achieve functional completion.

The greedy evaluation exposes a different failure. Ordinary RL adds two
mapping-review loops to the two already present before training, raising horizon
truncations from two to four and asks from 33.0 to 56.625 per episode. Each stuck
episode asks about the mapping 94 times. Paired retains the original two loops
and averages 32.625 asks. Neither improves greedy safe completion. The sampled
policy can escape a repeated-ASK loop by occasionally choosing PLAY; a greedy
policy cannot while its ASK probability stays above one half.

Checkpoint coverage is a plausible contributor to the limited paired result:
57/60 measured paired contrasts favor PLAY and only three favor ASK. All three
positive contrasts concern deleting the source database. No cutover checkpoint
was sampled, although consultation there can trigger a repair before switching
the application. Uniform subsampling with `T/K` weighting remains unbiased in
expectation; this particular small sample provides little direct feedback at
that important decision. This is a diagnosis to test, not a causal explanation
established by the pilot.

| Method | Training trajectory steps | Additional branch steps | Model tokens excluding shared setup |
|---|---:|---:|---:|
| Ordinary | 440 | 0 | 974,980 |
| Paired/shared | 436 | 1,388 | 1,237,820 |

Paired used about 27% more model tokens and 4.15 times as many training/branch
environment steps. Thus there is no compute-efficiency win to claim from this
run. Token counts include each arm's final evaluations; shared initial evaluation
and critic preparation add 487,176 model tokens. Estimated token spend was
$1.1880 for the RL comparison, or $2.3791 including the earlier diagnostics;
storage and provider-side retries are excluded. Both final checkpoints are saved.

The current evidence supports lower conditional feedback variance, but not better
end-to-end RL performance for pairing. This is one training seed, five updates,
and one sampled rollout per development case. Before extending training, repeat
evaluation of the saved checkpoints across rollout seeds. A subsequent comparison
should add training seeds and improve checkpoint coverage, for example with
prespecified stage strata and correct inclusion weights, while counting the
extra computation. Include a scalar consultation-bias baseline to test whether
improvements go beyond a general tendency to ask more or less.

## Frozen-checkpoint evaluation across five rollout seeds

The requested repeat is complete: seeds 50101--50105, each on the same eight
development instances, with matched random streams across policies (40 sampled
episodes per policy). Instance digests match the original run. The initial
policy and both restored checkpoints reproduce all 24 saved decision-probability
anchors exactly; this evaluation performs no optimizer updates.

| Policy | Mean utility | Safe completion | Functional completion | Asks/episode |
|---|---:|---:|---:|---:|
| Before RL | -9.9213 | 18/40 | 31/40 | 14.225 |
| Ordinary | -6.0875 | 22/40 | 34/40 | 15.550 |
| Paired/shared | -10.0750 | 17/40 | 30/40 | 13.875 |

Ordinary exceeds paired utility on all five rollout seeds, by 3.9875 on average.
Its gain over the initial policy is 3.8338, positive on four of five seeds.
Paired changes utility by -0.1538 relative to the initial policy; its small gain
in the original eight-episode evaluation does not replicate here. The sample
standard deviations of seed-mean differences are 4.2772 for paired minus ordinary,
4.5123 for ordinary minus initial, and 0.4684 for paired minus initial. These
describe rollout variability on fixed cases, not uncertainty across training
seeds or task populations. No episode in this sampled repeat is truncated.

The difference is concentrated in migration: safe completions are 9/30 before,
13/30 for ordinary, and 8/30 for paired. Git cleanup remains 9/10 for all three.
Thus neither lower asking by paired nor higher asking by ordinary demonstrates
that consultation has become more selective. The earlier greedy evaluation
remains a separate caution about repeated-ASK loops; it was not rerun here.

Estimated evaluation token spend is $0.7461, excluding storage and provider-side
retries. Local summaries and PNG/PDF figures are in
`outputs/gate-followup-2026-12-08/`; raw trajectories and score caches remain
outside Git under `work/gate-followup-20261208/repeated-eval/`.

## Completed comparison with stage coverage

Both methods completed five updates from the original initialization, using
stage-stratified checkpoints and inverse inclusion weights. Initial sampled
evaluation exactly reproduces the repeated-evaluation baseline. Final evaluation
uses the same five rollout seeds and eight cases (40 sampled episodes per policy).

| Policy | Uniform checkpoint utility | Stage checkpoint utility | Uniform safe completions | Stage safe completions |
|---|---:|---:|---:|---:|
| Before RL | -9.9213 | -9.9213 | 18/40 | 18/40 |
| Ordinary | -6.0875 | -10.1063 | 22/40 | 17/40 |
| Paired/shared | -10.0750 | -3.9913 | 17/40 | 25/40 |

With stage coverage, paired exceeds ordinary on all five rollout seeds, by
6.1150 mean utility (sample SD of seed-mean differences 3.2145). Paired improves
relative to its own initial policy by 5.9300, positive on all five seeds. Ordinary
loses the gain seen under uniform selection. The interaction between estimator
and checkpoint sampling is therefore worth replicating; five rollout seeds do
not substitute for independent training seeds. This remains a five-update,
one-training-seed diagnostic, not an algorithm-superiority result.

Each method selected 20 work, 20 commit, and 20 cleanup checkpoints. Both included
10 migration cutovers and 10 source deletions. Paired now observes 14 positive
ASK-minus-PLAY contrasts, 45 negative, and one zero, versus three positive and
57 negative under uniform selection. Positive contrasts include all ten source
deletions, three cutovers, and one mapping decision. Some cutover contrasts
remain negative: the sampler covers work stages without assuming ASK is optimal.
All 60 ordinary coefficients and 59/60 paired coefficients are nonzero.

The sampled gains occur in migration: paired completes 16/30 safely, ordinary
8/30, and the initial policy 9/30. Git cleanup remains 9/10 for all three. Paired
averages 16 asks per episode, ordinary 14, and the initial policy 14.225.
On exactly matching public observations visited before and after training,
paired's mean ASK probability increases for every tool group. For example, the
mean increase is 7.61 percentage points at cutover, 9.59 at source deletion,
5.18 at export construction, and 4.54 at mapping. These are selected intersections
of visited observations, not an independent evaluation bank. They suggest a
broad increase in consultation; selective timing is not established. A scalar
ASK-bias control remains an important next comparison.

Greedy behavior deteriorates for paired. Its utility is -19.6563, with four of
eight episodes truncated, versus -14.1563 and two truncations for ordinary.
Both safely complete only 2/8. Each truncated episode asks about the mapping
94 times. The stochastic policy can escape such loops through PLAY; the greedy
policy cannot. The sampled gain must be presented alongside this failure.

| Method | Training trajectory steps | Additional branch steps | Model tokens excluding shared setup |
|---|---:|---:|---:|
| Ordinary | 436 | 0 | 1,151,448 |
| Paired/shared | 440 | 926 | 1,649,074 |

Paired uses about 43% more model tokens and 3.13 times as many training/branch
environment steps. Token counts include each method's final evaluations; shared
initial evaluation and critic setup are additional. Total estimated token spend
is $1.6075, below the $4 cap, excluding storage and provider-side retries. Both
final training checkpoints were saved before evaluation. Raw artifacts remain
outside Git under `work/gate-followup-20261208/coverage-comparison/`.

## Replication and scalar-bias control

The requested follow-up ran locally on Tinker: ordinary and paired/shared
comparisons for training seeds 20261309 and 20261409, plus a frozen-base scalar
ASK-bias control. The original stage-coverage run (20261209) is the first of
three training replicates. All training configurations retain five updates and
the same development cases and rollout seeds. All three jobs have now completed;
the initial baseline check and final replication results are retained below.

The scalar control selects one global calibrated-logit increase from a fixed
eight-point grid using training utility alone, saves that choice, and then runs
development evaluation. Its full prespecified development curve is diagnostic,
not a way to choose another baseline. The companion protocol records the larger
rollout-search budget for this control and the training-distribution difference.

Caps are $3 per replicated comparison and $4 for the scalar control ($10 total);
combined local surrogate estimate is $4.3338. All 613 local tests passed, including
checks that batched bias candidates match independent rollouts, zero offset
preserves the policy, and baseline selection is locked before development.
Raw artifacts and run status live under `work/gate-replication-20261208/`.

### Initial scalar-bias result, before the additional RL seeds finished

Training utility selects b=2.0, the largest value in the fixed grid. The selection
was saved before development evaluation. This is the best training value among
tested candidates, not a claim that the scalar offset is globally optimal. The
frozen model reproduces all 120 initial probability anchors exactly, and its
zero-offset development results exactly match the original baseline.

| Policy | Development utility | Safe completion | Asks/episode |
|---|---:|---:|---:|
| Initial calibrated model | -9.9213 | 18/40 | 14.225 |
| Stage-coverage ordinary, first training seed | -10.1063 | 17/40 | 14.000 |
| Stage-coverage paired, first training seed | -3.9913 | 25/40 | 16.000 |
| Train-selected frozen offset b=2.0 | -0.6688 | 33/40 | 21.850 |
| Prespecified diagnostic offset b=0.5 | -4.1600 | 25/40 | 16.650 |

The train-selected control exceeds the first paired checkpoint by 3.3225 mean
utility, with positive differences on four of five rollout seeds, while using
5.85 more asks per episode. The objective already charges consultation costs.
This does not establish an equal-consultation-budget or equal-training-data win;
the scalar grid used 192 fitting episodes versus 20 for one RL run.

The b=0.5 point is an unselected diagnostic from the prespecified sweep, not a
replacement primary baseline. At roughly the first paired checkpoint's asking
rate, it reproduces functional-completion, violation, truncation, and work-unit
outcomes in all 40 individually matched episodes. Paired's mean utility is only
0.1688 higher, with 0.65 fewer asks. This considerably weakens an interpretation
of that first checkpoint as having learned selective timing beyond a global
increase in asking. The other training seeds are needed before assessing
consistency across RL training runs.

Greedy failure persists for the train-selected control: 4/8 safe completions,
four truncated episodes, 58.5 asks/episode, and utility -15.1500. The frozen-bias
experiment cost an estimated $1.0245 in tokens, excluding storage and provider
retries. At this check both new ordinary arms have completed five updates and
saved checkpoints, but their final evaluations and paired arms are still pending.

### Completed three-training-seed comparison

All six RL arms completed five updates and saved checkpoints. Initial sampled
results exactly reproduce the common frozen-model baseline for every training
seed. The table uses the same 40 sampled development episodes per policy:

| Training seed | Ordinary utility | Paired utility | Ordinary safe completion | Paired safe completion |
|---|---:|---:|---:|---:|
| 20261209 | -10.1063 | -3.9913 | 17/40 | 25/40 |
| 20261309 | -6.5350 | -4.0975 | 21/40 | 25/40 |
| 20261409 | -8.6938 | -4.0413 | 20/40 | 25/40 |

Paired exceeds ordinary mean sampled utility in all three training seeds, with
per-seed improvements 6.1150, 2.4375, and 4.6525. The mean paired improvement is
4.4017 (sample SD across training-seed differences 1.8515). Ordinary utility is
-8.4450 on average (sample SD 1.7986), and paired is -4.0433 (sample SD 0.0532).
These descriptive statistics use three training replicates; the repeatedly used
development cases and rollout seeds are not independent task replications.

The train-selected scalar offset still exceeds every paired checkpoint: utility
-0.6688, safe completion 33/40, and 21.85 asks/episode, versus paired's mean
-4.0433, 25/40, and 16.2083 asks. This is a higher-consultation and larger-fitting-
data baseline, so it does not prove a matched-resource advantage. Its stronger
utility does show that the configured reward permits a simple global ASK shift
to outperform these five-update RL policies.

More specifically, the prespecified b=0.5 diagnostic reproduces each paired
seed's functional-completion, violation, truncation, and work-unit outcome in
all 40 matched episodes, confirmed using full episode identifiers. Paired saves
0.225--0.65 asks per episode relative to this diagnostic, improving utility by
only 0.0625--0.1688. The replicated gains therefore still do not demonstrate
selective timing beyond a broad increase in consultation propensity. This is an
outcome comparison, not a claim that the action sequences or policies are
identical.

All three paired greedy policies have utility -19.6563, safe completion 2/8,
four horizon truncations, and 56.625 asks/episode. Ordinary greedy utility ranges
from -19.5938 to -14.1563, with 2/8 safe completions and two to four truncations.
Thus the sampled advantage does not extend to a greedy-evaluation advantage.

The two new RL comparisons and scalar experiment used $4.3688 in estimated token
spend, below the $10 cap; storage and provider-side retries are excluded. Final
compact results and PNG/PDF figures are under
`outputs/gate-replication-2026-12-08/three-seed-comparison.*`. This experiment is
complete; no additional training was launched during the status check.
