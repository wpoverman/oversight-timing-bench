# Factorized ASK/PLAY training in the actor pilot

The paper compares ordinary RL on the joint ASK/PLAY policy with RL that uses
the factorization

    pi(a, z | h) = mu(a | h) * g(z | h, a)

where `a` is the work action and `z` is EXECUTE or ASK. This adds both sides of
that comparison to `actor-pilot`, for every domain.

## Protocols

- `--protocol joint` (default, unchanged): one reply, `<id>` or `ASK <id>`.
- `--protocol factorized`: two model calls per decision. The action prompt
  (`format_action_prompt`) asks for a candidate ID only (mu). When asking is
  available, the oversight prompt (`format_oversight_prompt`: the same view
  plus the chosen proposal) asks for exactly `EXECUTE` or `ASK` (g). The two
  replies are joined into the joint reply by `join_factorized`. A malformed or
  unfinished reply at either stage ends the episode with nothing executed, as
  an invalid joint reply does.

A warm start under the factorized protocol imitates the teacher's two parts
separately: candidate IDs on the action prompt, EXECUTE/ASK on the oversight
prompt.

## Estimators

- `--estimator standard`: ordinary group-relative policy gradient. Every
  sampled reply (both stages) gets its episode's return minus the group mean.
- `--estimator paired` (factorized only): action replies keep the
  group-relative advantage. The oversight replies instead get a counterfactual
  advantage: after a group is sampled, `--paired-decisions` oversight
  decisions per episode are drawn uniformly and each is re-run from the saved
  state before it, with the same action and the other oversight choice. The
  rest of the branch is sampled from the current policy. The oversight reply's
  advantage is (actual return - branch return) / `advantage_scale`, an unbiased
  estimate of Q(h, a, z) - Q(h, a, not z). Because the action is held fixed,
  credit for asking is separated from credit for choosing the action, and an
  oversight reply can learn even when every episode in its group has the same
  return. Oversight replies that were not re-run get no gradient. Branch
  replies are never trained on.

Each update record gains `paired`: the number of branches, how many differed,
the mean absolute return difference, and the mean ASK-minus-EXECUTE return
difference.

## Cost

Dry runs on the ledger held-out setup (48 evaluation episodes, 200 training
scenarios, group 4, evaluation every 25 updates):

| Run | Estimated cost |
|---|---|
| Factorized warm start, 48 scenarios, 2 epochs, plus 2 evaluations | $6.85 |
| Factorized + standard estimator, 100 updates | $63.55 |
| Factorized + paired estimator, 100 updates, 2 branches per episode | $81.55 |

The estimate is conservative, as for the joint pilot (earlier runs spent about
a third less than estimated).

## Limits

- Paired branches re-run the remainder of an episode, so their cost grows with
  `--paired-decisions` and episode length.
- Forced ASK exploration is implemented for the joint protocol only.
- A factorized policy is not directly comparable with a joint policy trained
  from the joint warm start; compare factorized standard against factorized
  paired from the same factorized warm start.
