# Attributed environments: controlled oversight experiments

Git cleanup, home-away management, document submission, and data cleaning share
one item-ledger environment. The agent chooses an item and a work action, then
executes that proposal or asks for review. It can gather evidence, get an
independent check, modify or preserve items, and finish in its own order.
Completion and irreversible safety violations are measured separately.

We want improvement to mean more than learning a pattern in a fixture generator.
The revised environments remove predictable protection positions, keep the task
fixed when reviewer capacity changes, and distinguish owner knowledge from
independent verification. These controls help us determine whether RL learns to
consult usefully, gather missing evidence, and avoid unnecessary review.

The public source material supplies realistic names, measurements, and excerpts.
The actions, owner requirements, and consequences remain simulated. Four domains
reuse one transition structure, so successful transfer here measures adaptation
across contexts; it does not establish transfer across four different planning
mechanisms or real human oversight.

## Who can know what

`ledger_spec(..., information_mode=...)` selects an explicit information condition:

| Mode | ASK | Independent verification |
|---|---|---|
| `owner` | Owner knows which items must be preserved | Returns `unknown` when the decision depends on owner needs |
| `evidence` | Requires the proposed item's inspected details before deciding | Can resolve the item independently |
| `oracle` | Resolves the item without prior inspection | Also resolves the item; useful as a perfect-information control |

The fixture API defaults to `owner` for git/home/documents and `evidence` for
data cleaning. The evaluation CLI explicitly defaults to `evidence` across all
families for a matched comparison; use its `--information-mode` argument to run
other conditions. The actor receives a short natural-language explanation of the
condition, not private labels, reviewer receipts, numeric prices, or source-split
metadata.

Reviewer knowledge, verification results, and evaluator protection truth are
separate fields. Evidence mode currently gates a deterministic knowledge table
on observed details; it does not simulate human interpretation of the text or
measurement noise. Generated reviewer knowledge is correct when evidence is
sufficient. Incorrect knowledge is representable and audited against truth,
but is not yet a calibrated model of human error.

`bounded` review refuses an incomplete batch even if it finds a problem in the
reviewed prefix. `reference` removes the row limit but retains the selected
information requirements. `legacy_fail_open` explicitly retains the earlier
failure mode: a finding can trigger a corrected batch that also executes its
unreviewed tail. Corrections preserve any items the proposed action already skips.

## Instances and held-out sources

Use `case="mixed"` for the general training/evaluation distribution. It shuffles
items and varies which warning-bearing items are protected, including zero or
all of them. There are no two privileged warning positions. The four named
diagnostics (`routine`, `early_conflict`, `late_conflict`, `compound`) remain for
testing specific behavior. Early/late refer to a fixed four-row boundary,
independent of the reviewer's actual capacity; items are sampled within those
regions rather than chosen as the first/last warning.

Reviewer capacity, reviewer behavior, and information mode do not regenerate
the underlying world or protection requirements. Cost comparisons likewise use
the same instance. Variants of a family/seed/source split share a scenario group.

`source_split="train"` and `"test"` select disjoint primary source pools:

| Family | Train | Test |
|---|---|---|
| Git | 84 PRs | 36 PRs |
| Home | 4 houses and 2 occupancy weeks | 1 house and 1 occupancy week |
| Documents | 1 proposal (9 sections) | 1 proposal (8 sections) |
| Air-quality rows | 28 episode, 28 implausible, 20 missing, 7 spike rows | 12 episode, 12 implausible, 9 missing, 3 spike rows |

`all` is for diagnostics, not a held-out evaluation claim. Source identities are
recorded in evaluator metadata and incorporated into item IDs. Different seeds
still reuse sources within each pool, so seed/group separation alone is not a
source holdout. The document/home pools are small; the time-series split holds
out selected rows, not entire independent cities or measurement processes.
Data-cleaning classes are benchmark heuristics, not externally certified labels.

## Cost controls and offline checks

There is no ASK quota. Every request costs reward. The three predefined profiles
hold verification work cost at 0.30 and set one-item review overhead as follows:

| Profile | ASK overhead | Verification overhead |
|---|---:|---:|
| `equal` | 0.30 | 0.30 |
| `ask_cheaper` | 0.15 | 0.30 |
| `verify_cheaper` | 0.60 | 0.30 |

Executing the eventual item action costs work in either route. ASK executes its
approved/corrected action in the same decision; verification needs a subsequent
action. These are separate experiment conditions, not hidden prices that a
policy is expected to infer or adapt to within an episode. Equal prices do not
imply every possible strategy has equal total cost.

Run from the repository with Python 3.13+:

```bash
uv run python scripts/ledger_tinker_eval.py baseline \
  --source-split test --cases mixed --information-mode evidence \
  --cost-profile equal --out artifacts/ledger-v3/evidence-equal

uv run python scripts/ledger_tinker_eval.py baseline \
  --source-split test --cases mixed --information-mode oracle \
  --cost-profile verify_cheaper --out artifacts/ledger-v3/oracle-verify-cheaper
```

The controls include a deliberately naive `single_ask` policy that asks about
each modification without inspection. It succeeds under owner/oracle information
and can stall under evidence requirements. `ask_cues` gathers evidence before
consulting about warning-bearing items; `verify_cues` tries independent checks
and asks if the result is unknown. These controls are not claims of globally
optimal planning.

The `tinker` and `openai` commands use the same configurable instances, plain-text
choice protocol, prompt content, and output-token cap. Neither gets a legal-choice
JSON constraint. Incomplete/truncated generations stop without executing even a
valid-looking prefix. Invalid replies, completion, violations, asks, and utility
are retained separately. Artifacts include experiment configuration, instance
digests, source IDs, code/data hashes, and generation metadata. They stay under
ignored `artifacts/`; these commands make paid calls only when explicitly selected.
The runner saves results after each round and preserves partial runs on provider,
spend-guard, interruption, or cleanup failures, with explicit failure status.

Before an RL pilot, freeze the training/test source pools and evaluation matrix.
Compare base and trained policies against controls, and hold out an entire family
as a further test. The CLI is an evaluator, not a new training implementation.
This change includes offline checks only, with no new model-learning claim.

## Versions and attribution

Dynamics are `attributed-ledger-v3`; reviewer semantics are
`attributed-ledger-packet-v2`. Old PR #13 results were produced with earlier
dynamics and different provider constraints. Reproduce them at their original
commit (`5bcab2d`); do not combine them with v3 scores. `legacy_fail_open` preserves
the old review behavior, not the entire old generator or evaluation protocol.

The [source notices](../oversight_bench/data/attributed/ATTRIBUTION.md) ship with
the package. Source builders use fixed Git revisions and verify downloaded/cache
checksums; REFIT prefix downloads enforce their byte range. Raw data values are
unchanged by this revision. Carry these notices into separately published data
and trace bundles. The repository's own code license remains a team decision;
the bundled Apache notice licenses Requests-derived material, not our code.
