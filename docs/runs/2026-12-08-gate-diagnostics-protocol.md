# Frozen-feedback and gate-update diagnostics

The December 1 preflight left two different questions unresolved: whether paired
continuations reliably reduce feedback noise, and whether useful feedback can
move a strongly saturated Qwen consultation gate. These diagnostics precede a
larger ordinary-versus-paired RL comparison. They are not that comparison.

## 1. Repeated frozen-policy contrasts

Use Qwen3-8B with a fixed public work proposer, fixed reviewers, and the original
task/safety/work/consultation rewards. The gate samples ASK with probability
`0.05 + 0.90 * sigmoid(logp(ASK) - logp(PLAY))`. Its model weights remain fixed
throughout this experiment; repeated public prompts reuse cached scores.

Generate trajectories on owner-mode git cleanup with the symmetric bounded
reviewer, and migration with 0 or 12 downstream exports. Instance seeds are
3201/3202 for fitting and 9201/9202 for development, using their respective
instance pools. Select three checkpoints from each of five work stages in each
split: owner actions, mapping, inspection, export construction, and commitment.
Selection balances available case types and uses only stage/case metadata and a
fixed random seed, before examining branch returns. The resulting 30-state bank
is stratified and is not representative of on-policy state frequencies.

At each state, force ASK and PLAY on the same proposed action and run both to
termination under the frozen policy. Repeat 32 times with independent future
uniform draws and 32 times with shared future uniform draws, alternating method
order within a batch of four repetitions per method. Shared draws are aligned
by relative decision depth; each branch retains
its own state and conditional ASK probability. Environment transitions are
deterministic. Save every contrast and count all branch steps.

Report conditional contrast variance by checkpoint and stage, mean agreement
relative to Monte Carlo error, and sign disagreement. Use the first half of the
replicates to estimate a reference sign and the second half to assess it. Leave
uncertain reference signs unclassified. These signs are estimates, not an oracle;
no population significance claim follows from this small selected state bank.

## 2. Fixed-state optimization diagnostic

Freeze each state's mean ASK-minus-PLAY return from the shared-draw replicates.
Fit on the 15 fitting states and measure the remaining 15 development states.
Compare five optimizer updates from identical initial model weights using:

1. The original logit difference.
2. A fixed affine calibration: subtract the median fitting-state logit and divide
   by the larger of one and its population standard deviation. This calibration
   uses initial fitting-state scores only, with no rewards or development labels.

Both use Adam at 1e-5, rank-16 LoRA, the same fixed contrasts divided by 10, and
the exact derivative of their binary policy, including exploration and the
calibration's inverse-temperature factor. Rescore after each update. Report ASK
probability movement and mean `(p_after - p_before) * frozen_contrast` separately
on fitting and development states.

Calibration changes the initial policy. Compare improvement relative to each
arm's own start; a raw cross-arm score comparison would confound initialization
with learning. Fixed-contrast gain is a local optimization diagnostic under frozen
continuations, not achieved episode return or an on-policy RL learning curve.

## Execution and decision rule

`python -m oversight_bench.gate_diagnostics --out <local-output>` runs a local
linear control. `--dry-run` uses the cached Qwen tokenizer but a local surrogate
policy to estimate token cost without calling an API. `--live --prompt-key` runs
Qwen on Tinker with hidden credential entry. Raw states, scores, source snapshots,
branch samples, model checkpoints, and runtime/spend records stay outside Git.

The live diagnostic has a $6 estimated token-spend ceiling. The guard includes
forward-only scoring at the full training rate, but excludes checkpoint storage
and provider retries. The surrogate's token count is an estimate, not an upper
bound for Qwen trajectories. Seed: 20261208.

Choose the next experiment from these results: if pairing reduces variance but
the gate does not respond, address optimization before scaling RL; if calibrated
updates help on development states, compare ordinary and paired RL from the same
calibrated initialization. If pairing helps only some stages, investigate those
conditions and retain the negative results. Any subsequent learning comparison
must report both simulator steps and model-token cost, and must not count these
development states as an untouched final test set.

## 3. Follow-up: evaluation replication and checkpoint coverage

Repeat evaluation of the completed five-update pilot's initial, ordinary, and
paired/shared policies on rollout seeds 50101--50105. Each seed runs the same
eight development instances, giving 40 sampled episodes per policy. Use matched
random streams across policies. Verify instance specification digests and
reproduce 24 saved decision probabilities per policy (maximum error at most
1e-4) before evaluating. Load weights without making optimizer updates. Report
each seed's results and paired utility differences as well as aggregate results.
These are rollout replications on fixed instances, not new training seeds or
evidence of transfer. This stage has a $2 estimated-token cap.

Then rerun both training methods from the same calibrated base initialization,
with the original training seed (20261209), training instances (3301), five
updates, four episodes per update, learning rate 1e-5, and three selected
checkpoints per episode. Change only checkpoint selection: stratify visited
decisions into work, commit, and cleanup using public tool names. For migration,
cutover is commit and source deletion/archive is cleanup; for git cleanup,
branch deletion/retention is commit and finishing is cleanup. Select at least
one checkpoint from every visited stratum; allocate any spare slots to remaining
capacity and sample uniformly without replacement within each stratum. This
cannot provide feedback at stages a trajectory never reaches.

For a stratum with N visited decisions and k selected decisions, multiply each
selected decision's gradient contribution by N/(k * batch_size). This preserves
the original trajectory-sum objective in expectation. Both methods use the same
selection and weighting rule; no rewards, private labels, or branch outcomes
enter selection. Keep prompts, rewards, reviewer, proposer, calibration, and
exploration unchanged. Record selected tool/stage counts and signed contrasts.

Evaluate the rerun before training and after update five with the same five
rollout seeds and eight instances as above, plus the original eight-case greedy
evaluation. Save final weights before final evaluation. The rerun has a $4
estimated-token cap, for a combined follow-up cap of $6, excluding storage and
provider-side retries. Local surrogate token estimates are $0.72 for repeated
evaluation and $1.76 for the coverage comparison; they are not upper bounds.
Count simulator steps and model tokens separately: matching updates, trajectories,
and checkpoint counts does not match paired-branch computation. Interpret the
coverage result as a one-training-seed diagnostic, retaining negative results.

## 4. Training-seed replication and scalar consultation control

Repeat the completed stage-coverage comparison for training seeds 20261309 and
20261409, retaining seed 20261209 as the first replicate. These seeds are spaced
so the runner's `seed + 1000 * update + episode_index` random streams do not
overlap between training replicates. Keep five updates,
four training episodes per update, three stage-stratified checkpoints per episode,
the calibrated Qwen3-8B initialization, fixed work proposer, and all reward and
reviewer settings unchanged. Training instance seed remains 3301; development
instance seed remains 9401. Each final policy receives the same five sampled
rollout seeds 50101--50105 and eight-case greedy evaluation. Report each training
seed separately and average at the training-seed level. Reusing the same cases
and rollout seeds does not create 120 independent tasks.

The simple control keeps all model weights frozen and uses
`p(ASK) = 0.05 + 0.90 * sigmoid(calibrated_base_logit + b)`, with one global
nonnegative offset b. The fixed grid is 0, 0.125, 0.25, 0.5, 0.75, 1, 1.5, 2.
Evaluate each candidate on the eight training instances with rollout seeds
60101--60103 (24 episodes per candidate); select the largest mean training utility,
breaking exact ties toward the smaller offset. Save this choice before any
development evaluation. Neither private state nor development outcomes determine
the chosen offset. Verify that the unshifted frozen model reproduces saved
decision probabilities and the original five-seed development baseline.

Evaluate every prespecified grid point on the same development rollout seeds
as RL and once greedily per case. The train-selected offset is the primary
comparison. The full development utility/asking curve is a descriptive diagnostic;
do not select a different baseline after inspecting it. The control preserves the
base model's ranking of states by ASK propensity while changing its overall
consultation frequency. It is stronger than a state-independent coin flip.

The baseline deliberately receives a larger rollout search budget (192 fitting
episodes) than one 20-episode RL run; this tests a simple explanation of the gain,
not equal-data learning efficiency. Its training pool weights the eight cases
equally, whereas the RL minibatches balance the two families. Report that
difference and retain per-family results. No weights, observation contents,
environment dynamics, or costs change. Batch candidate rollouts together using
evaluation-only logit offsets that are never added to the policy's observation.

Both replicated comparisons have a $3 estimated-token cap each, and the frozen
bias control has a $4 cap: $10 total, excluding storage and provider-side retries.
Local surrogate estimates are $1.7403, $1.7142, and $0.8794 respectively. API jobs
may run concurrently, with independent output directories and spending guards.
Save source snapshots and checkpoints, and retain unsuccessful runs. If paired
does not reliably exceed the train-selected scalar control, do not describe its
gain as evidence of learned selective timing. Even a positive comparison needs
the greedy-loop caveat, further training seeds, and genuinely new task instances.

## 5. Complete coverage cells and rollout-matched scalar learning

Complete the LoRA estimator-by-checkpoint-sampler comparison by running uniform
selection for seeds 20261309 and 20261409. Reuse the completed uniform seed
20261209 and all three stage-coverage seeds. Each cell retains five updates,
four actor episodes per update, three checkpoint queries per episode, and the
same development instances and rollout seeds. The first uniform seed's 40-episode
results come from the verified frozen-checkpoint reevaluation, not its earlier
eight-episode evaluation.

For a closer parameterization control, run a frozen language model plus one
learned scalar b for all three seeds, under both ordinary and paired/shared
updates and stage-based checkpoint selection. Start b=0. The scalar enters after
the fixed calibration, so p(ASK)=0.05+0.90*sigmoid(z_base+b). Allow either sign;
do not project toward asking. Sum exactly the same weighted policy-gradient
coefficients used by the LoRA gate to obtain dJ/db. Optimize b locally with Adam:
learning rate 0.1 in calibrated-logit units, beta1=0.9, beta2=0.95, epsilon=1e-12,
gradient clip norm 1. These moments, epsilon, and clipping match the existing
Tinker optimizer defaults; parameter-space learning rates are different and no
learning-rate sweep is performed. The earlier larger-data grid remains a separate
control, not a source of extra fitting episodes for the scalar learner.

Match the actor trajectory count (20), optimizer updates (5), checkpoint count
(60), cohort schedule, four critic-preparation trajectories, and continuation
rule within each estimator. Actual trajectory lengths, branch steps, and token
costs can differ and must be reported. Frozen base scores may be cached and reused
across scalar arms and seeds; scalar updates never call the model-weight optimizer.
Use version checks to reject stale scalar gradients and save b plus optimizer
moments before final evaluation. Verify the initial policy against the reference.

The two missing uniform comparisons have $3 estimated-token caps each; all six
scalar controls share a $4 cap, giving $10 for this round. Surrogate estimates are
$1.8114, $1.8055, and $0.9796. Retain every seed and both sampled and greedy
evaluations. Complete the report only after the requested cells finish, with the
larger-data scalar grid clearly separated from this rollout-matched comparison.

## 6. Completed coverage and matched-scalar follow-up

All runs completed with five actual updates per arm. The two missing uniform
seeds and all three matched-scalar seeds used an estimated $4.3479656 in token
charges under the $10 combined cap. This is the guard's conservative accounting,
not an invoice. The implementation passed 617 tests.

| Parameterization / coverage | Ordinary sampled utility | Paired/shared sampled utility |
| --- | ---: | ---: |
| LoRA / uniform | −8.33 ± 2.04 | −7.09 ± 2.63 |
| LoRA / stage | −8.45 ± 1.80 | −4.04 ± 0.05 |
| Scalar / stage | −9.05 ± 1.61 | −4.40 ± 0.53 |

Means and sample SDs are over three training seeds; each policy uses the same
eight development cases with five evaluation draws. Paired wins in 2/3 uniform
LoRA seeds and 3/3 stage LoRA and scalar seeds. The matched scalar control
recovers about 94% of paired LoRA's gain from the initial −9.92 policy. Two scalar
seeds match their LoRA counterparts on all forty completion, violation,
truncation, and work-count outcomes; the other has two additional violations.
All learned greedy endpoints remain at 2/8 safe completion.

Uniform paired selection includes three cutovers and nine source deletions
across 180 queries; stage coverage includes thirty of each. Paired training adds
a mean 1,368 branch transitions under uniform selection versus 927 under stage
selection. Thus fixed query counts are not fixed simulation or model-token budgets.

The larger-data bias grid remains a separate control: 192 fitting episodes,
training-selected bias 2.0, development utility −0.67 and 33/40 safe completion.
Its full curve is exploratory and cannot replace the rollout-matched comparison.

Compact data, per-seed outcomes, outcome-matching checks, source hashes, and
regenerable figures are in `reports/final-2026/evidence/gate_factorial.json` and
`reports/final-2026/make_figures.py`. The updated report emphasizes conditional
feedback and checkpoint coverage, with limited evidence for newly learned
state-specific allocation beyond global calibration. Raw traces remain outside Git.
