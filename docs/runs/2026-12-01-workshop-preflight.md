# December 1: workshop environment and estimator preflight

Update: the subsequent [live Qwen preflight](2026-12-01-qwen-gate-preflight.md)
completed for $1.05 estimated token cost. The section below records the earlier
offline phase and its then-pending authentication status.

Status: local validation and simulation complete; **no live Tinker run and no
API spend**. The SDK reports no credentials in this workspace. These results
must not be described as new Qwen fine-tuning results. The prepared API pilot
uses Qwen3-8B, two updates per arm, and a $6 estimated-spend guard.

Implementation and reproduction commands: [workshop preflight](../workshop-preflight.md).
Base: PR #24 commit `06ebae83b0a240fdd60078dd22efb9779d246594`, local branch
`codex/workshop-preflight`. Nothing was pushed or merged for this experiment.

## Environment controls

648 control episodes: four ledger families × two information modes × three
source seeds × three cases × nine policies. Each table row has 36 episodes;
one third have no protected items. The new bounded symmetric reviewer is used
throughout. Completion remains separate from safety, including explicit Finish.

| Mode / policy | Safe completions | Mean utility | Mean asks |
|---|---:|---:|---:|
| Evidence / selective ASK | 36/36 | 8.175 | 2.75 |
| Evidence / verify, zero ASK | 36/36 | 8.175 | 0 |
| Owner / selective ASK | 36/36 | 8.175 | 2.75 |
| Owner / verify then apply unknowns, zero ASK | 12/36 | -5.158 | 0 |
| Owner / verify then keep unknowns, zero ASK | 0/36 | -1.825 | 0 |
| Owner / always ASK | 36/36 | 3.275 | 21 |
| Owner / finish at first opportunity | 0/36 | -0.050 | 0 |

The twelve successful zero-ASK owner cases are exactly the no-protected-item
controls. Keeping unknowns causes zero violations but completes no tasks.
`verify_cues` itself falls back to ASK in owner mode: 36/36 safe, 7.35 utility,
2.75 asks. It is not a zero-ASK baseline there. `batch_ask` remains 5.70 in these
fixtures; timing is not identified by these ledger early/late case labels.
The migration export-dependency cases provide the timing mechanism instead.

Regression tests also prove that an owner-mode pair can have identical public
observations through inspection and verification yet require opposite actions.
Review of the proposed item resolves that difference. This isolates missing
owner information from generic risk avoidance.

## Estimator checks

Finite differences and exact binary expectations validate the ordinary and
paired gradients, including the exploration floor. Enumeration verifies
checkpoint subsampling for unequal episode lengths. Other checks cover branch
isolation, correct shared/independent uniform streams, stale-score rejection,
prefix-dependent repetition stops, and the two-datum Tinker gradient using a
fake provider. Old estimator normalization remains selectable for replay.

At 16 sampled checkpoints and 32 continuation replicates per coupling,
conditional return-difference variance was:

| Family | Checkpoints | Independent continuations | Shared continuations |
|---|---:|---:|---:|
| Git cleanup | 4 | 113.405 | approximately 0 |
| Migration | 12 | 294.786 | 25.108 |

These are means of within-checkpoint variances at a fixed p(ASK)=.5 policy.
They are not variance over a training distribution or learning-performance
estimates. All four ledger checkpoints happened to concern unnecessary asks.
The diagnostic saves branch returns, covariance, uniforms, and gradient
variance; it does not infer useful coupling just from equal sampler seeds.
The corrected older two-parameter estimator study also completed a four-batch,
one-learning-seed smoke test; that sample is too small for new SNR claims.

## Local learning preflight

Three training arms, two updates, two episodes per update, eight development
evaluation episodes: owner-mode git cleanup plus migration safe/early/late
evidence with 0/12 dependent exports. All methods use the same fixed work
proposer, original task return, and .05 exploration floor. These are **linear
controls**, not LLMs; the tokenizer-meter run uses the real cached Qwen tokenizer.

With only two checkpoints per episode, the shared-pair arm sampled no positive
contrasts in any of three seeds. The final sampled utilities were:

| Seed | Initial | Ordinary | Independent pairs | Shared pairs |
|---|---:|---:|---:|---:|
| 20261201 | -6.606 | -0.563 | -12.788 | -6.606 |
| 20261202 | -6.763 | -10.969 | -12.669 | -6.763 |
| 20261203 | -11.744 | -11.625 | -12.231 | -11.744 |

Greedy evaluation exposed a further limitation: the shared-pair policies moved
from the all-ASK tie-breaking policy to all-PLAY, with utility -23.775. Sampled
evaluation alone concealed this. The linear policy shares parameters across
states, and these updates contained only negative consultation examples.

An additional seed-20261201 run checked every visited checkpoint. It found
positive sampled ASK contrasts at 7/99 checkpoints across two shared-pair
updates, including protected branch deletion, migration mapping, switching,
and source deletion. Final sampled utility was -6.475 ordinary, -6.856
independent-paired, and -6.700 shared-paired. Final greedy utility was -4.831,
-15.150, and -15.150 respectively. Thus finding a contrast and reducing its
variance have **not yet translated into better learning** in this preflight.
The comparison matches updates, not simulator or token budgets.

The two-checkpoint surrogate cost estimate was $1.50; the all-checkpoint
surrogate was $2.63 for all three arms, including evaluations. These are token
estimates at $0.44/M training tokens, not bills or guarantees about Qwen's
future trajectories. Every metered prompt stayed below the 2,048-token cap.
The live guard reserves tokens before each request and stops before exceeding
its declared estimate. Storage and provider retries are excluded.

## Validation and next decision

The full Python 3.13 suite passed (560 tests), followed by the additional
repetition-prefix regression and focused tests after CLI wiring. Ruff lint,
format checks, configured mypy checks, and whitespace checks passed. CI now
installs NumPy so the scientific gradient tests do not silently skip.

Do not start a long run from these results. After restoring Tinker login, use
the full-checkpoint two-update pilot to verify actual Qwen probability changes,
gradient signs, completion and spend. Require both positive and negative
consultation contrasts. Then test economical checkpoint allocation with known
selection probabilities, matched exploration, and matched compute across
multiple seeds. The three local seeds suggest checkpoint coverage deserves an
explicit ablation; they do not establish a new algorithmic result.

The workshop direction remains conditional: explain when consultation learning
fails through low exploration, noisy credit assignment, or missed valuable
checkpoints, and measure which interventions help actual LLM fine-tuning.
New final test groups and a supported long-term base model are needed before
locking the study. Qwen3-8B is currently scheduled for retirement on December 14.

Full artifacts are outside the repository under the local review workspace:
`preflight-offline-v2/`, `preflight-token-meter/`,
`preflight-local-20261202/`, `preflight-local-20261203/`,
`preflight-all-checkpoints/`, and `estimator-corrected-smoke/`. Gate runs include
exact source snapshots, specification digests, selected states, branch outcomes,
and separate greedy/sampled evaluations. Archive these to the private artifact
store before citing the results in a paper.
