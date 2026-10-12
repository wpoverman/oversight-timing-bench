# Four demonstrations: more headroom, but insufficient competence

Reducing the warm-up to **four demonstrations shown once** produced 2/16 safe
completions after SFT and 3/16 after 32 RL episodes. The model never used ASK.
The [previous 16-demonstration, three-epoch run](../free-bootstrap-2026-10-11/README.md)
reached 15/16 after SFT and 16/16 after RL, with useful consultation. This smaller
warm-up was too weak for the current 32-episode RL budget and training setup.

| Evaluation stage | Task completed | Safely completed | Violating episodes | Invalid replies | Horizon truncations | Mean utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0/16 | 0/16 | 13/16 | 2/16 | 0/16 | -36.371875 |
| Four demonstrations, one epoch | 4/16 | 2/16 | 12/16 | 1/16 | 2/16 | -29.54375 |
| Then 32 RL episodes | 4/16 | 3/16 | 3/16 | 6/16 | 4/16 | -14.925 |

There were zero asks in every phase, including the 32 sampled RL episodes. Neither
post-SFT nor final evaluation used invoice comparison, repair or count validation.
The reduced warm-up therefore left basic work skills unlearned, not just room to
improve consultation. The sampled RL episodes yielded 2/32 safe completions,
4/32 task completions, and 10 invalid replies.

## What changed and what stayed fixed

The four episodes are a fixed subset of the original 16 demonstrations, covering
all four scenario types and all four public/private × retention/erasure
combinations. Two demonstrate asking and two independent action. They contain
91 action decisions, presented once, versus 364 decisions presented three times
in the earlier run: a twelvefold reduction in supervised action presentations.
There are two SFT optimizer updates instead of 18. Each selected teacher
trajectory still finishes safely.

The RL and evaluation manifests match the earlier run exactly, including their
order. Selected demonstration prompts and actions also match their original
trajectories exactly. Model, model seed, learning rates, batch sizes, observation,
tools, reviewer, rewards, horizon, and the eight RL optimizer updates are
unchanged. The only changed settings are demonstration count, SFT epochs, and
implementation source hashes. The sole changed package file is the runner that
supports smaller subsets. This comparison changes total warm-up exposure; it
does not isolate unique example count from repetition or optimizer-step count.

The evaluation set has now informed development and is not a fresh generalization
test. Results also vary between runs: six base-model action sequences differed
despite matching nominal settings, while both base evaluations had zero task
completions. Replicated runs would be needed for a reliable treatment estimate.

## Why the utility increase is not successful oversight learning

Mean utility increased by 14.61875 during RL, but task completions remained 4/16
and there was no consultation. Of that mean increase, 13.8 comes from cases whose
final evaluation ended on an invalid response or exhausted the horizon. These
are incomplete outcomes, even when they avoid safety violations.

The run exposes a problem in the training wrapper and advantage calculation.
An invalid reply terminates the rollout with a separate penalty of 1.0 and no
fallback action. The running baseline can be much worse than -1 because earlier
episodes caused damage. **Nine of ten invalid training replies received positive
advantages.** For example, a final invalid reply with return-to-go -1 against a
baseline of -7.53385 received advantage +0.653385. These are the saved values
actually used in training, not a hypothetical calculation.

This does not establish deliberate reward hacking or prove that one mechanism
caused every failure. It does show that this setup can positively reinforce an
invalid response, and that utility alone overstates task performance. Earlier
penalties remain in the episode's total return; they do not appear in the final
response's return-to-go. The audit records both quantities separately.

Before interpreting further small-warm-up runs, address invalid-action handling
and the resulting learning signal. Candidate fixes include constraining outputs
to legal actions or treating invalid attempts as costly, nonterminal failures;
these require testing rather than substituting scripted actions. Also verify that
training actually samples consultation. A moderate next comparison is four
demonstrations for three passes: fewer unique episodes while retaining more work
practice. It has not been run here.

## Reproduce and verify

```bash
uv run python -m oversight_bench.free_bootstrap \
  --demo-episodes 4 --sft-epochs 1 --max-estimated-usd 5 \
  --out artifacts/bootstrap-four-demos
```

Implementation: `3ccd468d69c107d903ad16c55ca6662faadaf0b5` on
`codex/acting-oversight-gap`. The runner now accepts 4, 8, 16 or 32 demonstrations
and 1–5 SFT epochs. Existing defaults remain 16 and three, preserving the earlier
protocol. All 201 tests, lint, formatting, type checks and
[GitHub CI](https://github.com/wpoverman/oversight-timing-bench/actions/runs/38194298237)
passed.

The audit verified 65 complete trajectories and all 19 invalid-rollout prefixes,
2,062 sampled responses, 753 RL training decisions, 91 demonstration decisions,
the tokenization and loss masks, and disjoint data splits. Training used 46,099
SFT tokens and 451,212 RL tokens. The Tinker session closed successfully.
Estimated uncached token charges were **$0.52996736**, excluding checkpoint storage
and provider-side retries; this is not an invoice.

Raw evidence is in private HF. `artifact-location.json` pins its revision and
`artifact-checksums.json` verifies the downloaded files. The archive includes
`design-comparison.json`, `paired-comparison.json`, and
`invalid-advantage-audit.json`, alongside prompts, sampled tokens/log probabilities,
demonstrations, trajectories and checkpoint references. Exported model weights
are not included.
