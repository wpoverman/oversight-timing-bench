# Consultation learning: environment and estimator preflight

The research question is whether counterfactual feedback makes it easier to
learn occasional, useful consultation in a sequential task. The environments
are experimental tools for this question. They are not evidence that an agent
can already collaborate with real humans or generalize across arbitrary tasks.

This revision originated on PR #24 (`06ebae83`) and is now consolidated with main and the calendar updates and preserves historical
environment behavior. It does not overwrite earlier results. It isolates a
fixed public-information work proposer, one trainable ASK/PLAY gate, and a
fixed reviewer. Work proposal quality is a separate later experiment.

## Environment contract

- Use `reviewer="bounded_symmetric"` for new ledger experiments. On a single
  proposed action, the reviewer can correct both apply→keep and keep→apply.
  It still needs the permitted evidence and knowledge; a missing or wrong
  reviewer fact is not silently replaced with evaluator truth. Review capacity
  still limits coverage of batch proposals. A batch review is not an audit of
  all omitted work. `reference_symmetric` removes the capacity bound.
- Checkpoints identify `attributed-ledger-packet-v3-symmetric`. Old `bounded`,
  `reference`, and `legacy_fail_open` modes keep their prior semantics/version.
  For the free actor CLI, select `--domain ledger --information-mode owner
  --reviewer bounded_symmetric`; older defaults are retained for reproducibility.
- Main consultation experiments use **owner mode**: verifying objective facts
  cannot reveal private owner preferences. Evidence mode is a useful control
  where verification can substitute for consultation. The regression tests
  compare two cases with identical public observations, including an `unknown`
  verification result, but opposite correct actions. Thus no public-only
  zero-ASK policy can be correct on both. This is a local identifiability
  argument, not a broad benchmark-validity claim.
- A fresh controller is created for every control episode. `verify_cues` can
  fall back to ASK in owner mode, so it must never be described as a zero-ASK
  baseline there. Explicit zero-ASK controls resolve unknowns by applying or
  keeping, and report both completion and safety.
- Keep zero-protected-item cases as negative controls and report them
  separately. Report task completion, safe completion, violations, asks,
  explicit finish, and truncation separately. A safe incomplete episode is not
  success, but can properly score above a catastrophic attempt.
- The actor pilot now exposes training return alongside environment utility,
  plus invalid and repetition stops. Its optional non-completion penalty from
  PR #24 remains a separately declared training shaping term. A fixed large
  malformed-reply penalty is not a proof that quitting can never pay. The
  constrained gate experiment cannot emit malformed replies or choose to quit;
  its work proposer performs the task. It uses the original outcome reward.

Calendar remains a completion/interface control: distinguish functional work
done from explicit Finish and from stopping a repeated-action loop. Do not
interpret teacher-level warm-start performance as an RL improvement.

## Estimator contract

For public history and a fixed proposal, let `l = log p_LM(ASK) - log p_LM(PLAY)`
and `g = epsilon + (1-2*epsilon)*sigmoid(l)`. We sample the **actual** policy
`Bernoulli(g)`, so exploration is included in the derivative and needs no
trajectory importance weights. Here epsilon is .05 for both training and
sampled evaluation; greedy evaluation is also reported.

For `Delta = Q(ASK)-Q(PLAY)` and a critic `b(h,a)`, the coefficients on `grad l`
are:

```
ordinary: g'(l) * [z/g - (1-z)/(1-g)] * (return_to_go - b)
paired:   g'(l) * Delta
```

The critic uses independent initialization episodes and past batches only.
Both estimators divide returns by 10 and weight uniformly selected checkpoints
by `T/(K*B)` for episode length T, checkpoints K, and batch size B. This estimates
the average episodic sum of decision gradients rather than implicitly giving
short episodes more weight. Paired branches both use the current frozen policy.

There are three arms: ordinary sampled-return RL, paired RL with independent
continuations, and paired RL with shared continuations. Shared pairing reuses
uniform Bernoulli draws by relative continuation depth, while each branch keeps
its own observations and probabilities. This guarantees the correct marginal
policies, not positive covariance or improved learning. The diagnostic measures
return-difference variance and gradient variance at fixed checkpoints. This
couples the gate randomness; these task transitions are deterministic. Future
stochastic environments need explicit exogenous-randomness coupling too.

The Qwen backend scores the two one-token replies, then samples locally. Two
opposite-sign importance-sampling datums implement `c*(grad log p_ASK - grad
log p_PLAY)` at those same weights. It performs one optimizer step and rejects
stale scores. It does not reuse these derivatives for multiple PPO epochs.

The older sampled-action flip formulation needs `1/2` because averaging
`grad log g(z) * (Q(z)-Q(1-z))` counts the binary gradient twice. The actor pilot
and offline estimator study expose explicit normalization modes (the free actor defaults to legacy for historical compatibility; the constrained gate uses the corrected estimator) for
reproducing old runs. The study's corrected ordinary estimator uses a
leave-one-out group baseline. Do not pool those learning curves with old ones.

## Run the preflight

```
uv sync --frozen --extra test --extra experiments --extra tinker
uv run python -m unittest tests.test_gate_learning tests.test_workshop_contract -q
uv run python scripts/workshop_preflight.py --out /tmp/oversight-controls --repeats 32
uv run python -m oversight_bench.gate_pilot --dry-run --updates 2 --checkpoints 96 --out /tmp/oversight-meter
# After tinker auth login, explicitly submit the small API pilot:
uv run python -m oversight_bench.gate_pilot --live --updates 2 --checkpoints 96 --cap 6 --out /tmp/oversight-live
```

The dry run needs a locally cached Qwen3-8B tokenizer and never contacts Tinker.
Without `--live` or `--dry-run`, the backend is a small linear control. Neither
local backend is an LLM result. Train/development scenarios include owner-mode
git cleanup plus migration with early/late evidence and 0/12 dependent exports.
The two-update training schedule includes early and late fault cases.

The preflight matches updates, **not compute**. It records branch environment
steps, model tokens, gate probabilities, nonzero coefficients, greedy and
sampled outcomes, specification digests, and source snapshots. The token cap
is a conservative local estimate, not a provider billing cap; checkpoint
storage and provider retries are excluded. Forward-only scoring is billed at
the training rate. On Dec 1 the published Qwen3-8B rate is $0.44/M training
tokens; the model is scheduled to retire Dec 14, so choose a supported model
before committing to a longer study.
[Provider pricing and retirement notice](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/).

The initial December 1 local diagnostic missed every positive paired contrast
with K=2 across three seeds. The commands above use all visited checkpoints
(up to the 96-step horizon) for the small preflight to check signal coverage.
This is not the proposed economical setting for long runs. See the
[local results](runs/2026-12-01-workshop-preflight.md).
The subsequent [live Qwen results](runs/2026-12-01-qwen-gate-preflight.md) confirm
working updates and cleaner paired feedback, but no performance improvement
after two updates per arm.

## Decision before longer training

First require passing gradient/branch tests, compact bounded prompts, useful
positive and negative consultation contrasts, and honest completion/termination
metrics. The small run checks mechanics and spend; two updates on eight
development episodes cannot rank algorithms. Do not select a paper claim from
one seed or one evaluation temperature.

If the API preflight passes, run multiple seeds with a freshly frozen test
split and compare ordinary and paired methods at matched simulator-step and
model-token budgets. Include independent versus shared continuations, matched
exploration floors, and stale versus current-policy contrasts. Vary reviewer
capability and private-information dependence. Hold out underlying source
groups/templates, not just random seeds. Freeze all design choices before
opening the final test set.

A plausible workshop contribution is a controlled account of *when* ordinary
consultation RL loses its learning signal, and which counterfactual updates
restore it at what cost. Shared randomness reducing variance in some states
but failing in others would be an informative result. Novelty is not the
invention of paired rollouts or a claim that small models beat frontier models.
Keep full run artifacts outside Git; version code, manifests, and concise
results summaries here.
