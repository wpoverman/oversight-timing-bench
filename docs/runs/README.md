# Results and run artifacts

The latest experiment [reduced the warm-up to four demonstrations shown once](free-bootstrap-four-2026-10-11/README.md). Safe completion reached 2/16 after SFT and 3/16 after 32 RL episodes, with no consultation. This weaker starting point also exposed positive training advantages on invalid replies, so the utility gain should not be read as successful oversight learning.

The preceding [16-demonstration, three-epoch warm-up followed by work/ASK RL](free-bootstrap-2026-10-11/README.md) improved the same evaluation cases from 0 safe completions before training, to 15 after demonstrations, to 16 after 32 RL episodes. The final model consulted in all eight private-instruction cases and one public case. Most of the gain came from demonstrations; RL corrected the remaining unsafe guess and introduced one unnecessary ask.

The preceding [RL-only work/ASK pilot](free-rl-2026-10-11/README.md) improved utility after 24 training episodes but produced no consultation or successful completions. The newer run changes both the input and case mixture, so these separate runs are not a matched SFT ablation. Both use the work-selection environment and are not directly comparable to the older binary controller.

The [200-episode report and learning curve](migration-timing-luna-200-2026-10-06/README.md) covers the compact-input, cost-only ASK/PLAY controller with a fixed workflow. Safe completion remains 6/8 on that evaluation set; the best measured utility was at 120 episodes, with no further improvement by 200.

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
