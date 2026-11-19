# Getting the calendar domain ready for RL

## What went wrong on Oct 19 (`artifacts/actor-pilot/calendar-warm-2026-10-19`)

- **Base Qwen3-8B loops.** In every evaluation week it chose "set automatic
  replies" again and again for all 64 steps (mean utility -515). That action
  stays on the candidate list after it has run, and nothing stops a policy from
  choosing it forever.
- **The warm start was too small, so the model memorized IDs.** 8 scenarios,
  2 epochs, learning rate 1e-4 (233 demonstrations). After it, half of the
  evaluation weeks stopped within about 10 steps with "Candidate is not
  available": the model replied with candidate IDs from its training weeks (one
  even a hex digit short) instead of copying from the current list. The ledger
  warm start that works used 32 scenarios, 3 epochs and 3e-4 (684
  demonstrations), with no invalid replies afterwards.
- Calendar weeks are about 2.5 times larger than ledger episodes: about 30
  teacher decisions, up to 75 candidates and about 14k-character prompts
  (ledger: 22 decisions, 42 candidates, 8k characters).

## Changes

- `--max-repeated-actions N` (actor pilot; default 0 = off): an episode that
  chooses the same reply N times in a row stops with the invalid-reply penalty.
  This turns a 64-step loop into a cheap, clearly penalized failure. The
  teacher never repeats a reply, even with N = 2, so this does not change
  what a correct policy can do.
- `scripts/ledger_tinker_eval.py openai --domain calendar` evaluates OpenAI
  models on exactly the actor pilot's calendar evaluation weeks (every case for
  each seed), to check that the interface is solvable by a strong model and to
  give a frontier reference row.

## Recommended run (when Tinker is available)

1. Warm start only: 48 scenarios, 3 epochs, learning rate 3e-4,
   `--max-repeated-actions 3`, evaluated on seeds 0-1 (10 weeks). Dry-run
   estimate $9.80.
2. RL from that state: 100 training scenarios (50 updates), group 4, learning
   rate 4e-5, evaluation every 25 updates, `--max-repeated-actions 3`.
   Dry-run estimate $37.58.

Go on to step 2 only if the warm-started model completes some weeks without
invalid replies; otherwise increase the warm start first.
