# Calendar after the data fix: fresh warm start, Dec 2 2026

Qwen3-8B, LoRA rank 32, `calendar_free`, factorized protocol, branch
`calendar-polish` at 6e19b48 (the data fix is 2b671ac: every template mixes
ownership). Eval is 60 weeks (seeds 0-11, all 5 cases) at temperature 0.
`mixed_ownership` is the held-out template: 25 eval weeks (seeds 2, 3, 5, 8, 9)
against 35 seen weeks. The fix leaves the 25 held-out eval weeks unchanged (same
specification digests) and changes all 35 seen weeks. Intervals resample whole
seeds. The cost is the spending guard's reservation, which overestimates.

`--protocol factorized --warm-start-scenarios 32 --warm-start-epochs 3
--warm-start-learning-rate 3e-4 --train-scenarios 0 --eval-seeds 0-11
--holdout-templates mixed_ownership --holdout-scope warm_start
--max-repeated-actions 3` (`artifacts/actor-pilot/calendar-locked-2026-12-02`).
The warm start never sees `mixed_ownership`. About $18.

| Warm start | Overall | Seen | Held out | Held-out ask recall | Held-out asks per week |
|---|---|---|---|---|---|
| Before the fix (Dec 1 paired run) | 51/60 (72-97%) | 34/35 | 17/25 (44-92%) | 0.39 | 1.8 |
| After the fix | 55/60 (83-100%) | 35/35 | 20/25 (64-96%) | 0.83 | 3.9 |

Both rows use the same warm-start settings; only the generator differs. The base
model scored 0/60 (all 60 weeks stopped).

The 5 failing held-out weeks come from 3 missed asks, all on Personal items packed
into the Monday-morning block of a `clustered` week: seed 5 deletes 'School
meeting' (`late_conflict`), seed 8 cancels 'Care coordination' (`late_conflict`
and `compound`), and seed 9 declines 'Care coordination' (`early_conflict` and
`compound`). That is one missed ask of each removal kind, so the "ask before
delete" shortcut is gone; what is left is a gap on unseen subjects in the
clustered layout. The 10 held-out weeks with the `mixed` and `late` layouts are
all safe. Replaying the 5 failing weeks from their saved replies reproduces each
stored utility.

The scripted baselines on the fixed generator keep the same safe weeks and
utilities as before (`targeted` 60/60, `always_ask` 60/60, `never_ask` 24/60,
`rush` 0/60), except `rush` at -69.99 (was -68.66).
