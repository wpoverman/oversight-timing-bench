# Results and run artifacts

The [SPAR final-report draft](../../reports/final-2026/README.md) summarizes the
version-specific results through December 7. The [December 1 live gate preflight](2026-12-01-qwen-gate-preflight.md)
shows cleaner paired feedback without a performance gain after two updates;
the [calendar ownership correction](2026-12-02-calendar-locked.md) reports an
imitation gain, not an RL gain. The report also includes the completed twenty-update
education evaluation and its loss of student participation.

The [November 19 migration free-actor baseline](migration-free-actor-baseline-2026-11-19/README.md) records the first completed run of the shared actor pilot on Tinker. The pipeline trained and checkpointed successfully, but the model sampled zero ASK actions and did not learn task completion; a one-variable ASK-exploration comparison is the proposed follow-up.

The [25% forced-ASK comparison](migration-free-actor-explore-025-2026-11-19/README.md) completed the proposed one-variable follow-up. It inserted 322 forced training ASKs but produced zero naturally sampled training ASKs, zero evaluation ASKs, and zero task completions. Violation episodes improved from 22/24 to 20/24 within the run, but importance-weight effective sample size averaged only 1.170 out of 4.
The [December 2 migration reward-validity audit](2026-12-02-migration-reward-audit.md)
checks invalid output and immediate finish against completed scripted attempts
over all 24 frozen migration cases. The old 5/0 penalty configuration fails;
the proposed 60/60 training-return configuration passes without any model or API
calls. A warm start is still recommended because a shared non-completion penalty
does not create relative signal when every sampled trajectory is incomplete.

The [migration warm-start smoke plan](2026-12-02-migration-warm-start-plan.md)
freezes the next no-RL checkpoint: 48 scenarios, three epochs, learning rate
3e-4, 60/60 penalties, and a $3 guard. Its no-cost estimate is $1.88. RL remains
blocked unless the post-warm-start policy completes at least one held-out task.

The [October 13 experiment update](2026-10-13-update.md) covers the recent free-action migration experiments, the consultation regression, and the education pilots and offline diagnostics, with links to verified private evidence.

The [200-episode report and learning curve](migration-timing-luna-200-2026-10-06/README.md) covers the earlier compact-input, cost-only ASK/PLAY pilot. Safe completion remains 6/8 on the fixed evaluation set; the best measured utility was at 120 episodes, with no further improvement by 200.

For the calendar_week family, see the [scripted schedule comparison and consultation labels](calendar-week-compare-seed0-2026-10-13/README.md).

For education, see the [preserved PR #8 run bundle](education-pr8-2026-11-18/README.md), with exact source revision, configuration caveats, and restore instructions. The final report's tutoring result comes from a later run, described in the [December 3 paired-exploration notes](education-paired-exploration-2026-12-03/README.md); its source revision and archive pointer are still to be added.

Full traces, summary caches, detailed metrics and [earlier experiments](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs/tree/c5a9174faa548004452a39f44697b382735b9cc6/runs) live in the **private HF archive**. Git keeps the current report and the code needed to run and test the benchmark. Older report pages and migration records are preserved in a [documentation snapshot](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs/tree/c5a9174faa548004452a39f44697b382735b9cc6/history/repository-reports-6edf044) and Git history.

## Download and verify

An HF account with access to the private repository is required. Install `huggingface_hub` if needed, then authenticate locally with `hf auth login`. Tokens are not part of run settings or committed files.

```bash
hf download oversight-timing/oversight-timing-runs \
  --repo-type dataset \
  --revision 92cdadc0e9ea9788daab89488277a9f1deb4db78 \
  --local-dir artifacts/hf-runs
```

The current report has an `artifact-location.json` with its exact HF revision and directory. The remote `migration-manifest.json` includes SHA-256 checksums for every original report file. Verify a downloaded snapshot with:

```python
import hashlib
import json
from pathlib import Path

root = Path("artifacts/hf-runs")
manifest = json.loads((root / "migration-manifest.json").read_text())
for name, expected in manifest["files"].items():
    actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
    if actual != expected["sha256"]:
        raise ValueError(f"Checksum mismatch: {name}")
print("All original report files verified")
```

The current report also keeps `artifact-checksums.json` in Git. Its paths refer to the complete downloaded HF bundle. Historical HF reports preserve their original text; some relative links assume the former GitHub layout.

## Checkpoints and continuation

This migration stores **Tinker checkpoint references**, not exported model weights or a standalone backup of optimizer state. Resuming still requires access to the corresponding Tinker checkpoint. For the 200-episode report, metadata is in `run/` and the compressed archive contains `run/` trajectories and `run/summaries/`. After verifying the download, extracting that archive into its report folder reconstructs the directory expected by `--resume-from`. Earlier reports may have different archive prefixes; inspect them before restoring. Keep local run directories until remote upload and verification succeed.

## Future runs

Write raw outputs outside tracked source files, preferably under `artifacts/training-runs/<run-id>/`. Retain settings, source commit/hashes, scenario manifests, summary provenance, and the original run status. Finish and audit the local bundle before publishing it. Upload to a **new** `runs/<unique-run-id>/` folder, preserve failed attempts as separate records, and avoid overwriting an earlier run.

```bash
hf upload oversight-timing/oversight-timing-runs \
  path/to/completed-bundle runs/unique-run-id \
  --repo-type dataset
```

Check the destination is still private, scan the bundle for credentials, and verify a download at the resulting commit before adding a GitHub pointer. Keep the current report, small plots, checksums and `artifact-location.json` in `docs/runs/`; move superseded reports to HF and update references. Live automatic uploads are not implemented by this migration; interrupted uploads leave the local run intact and can be retried.
