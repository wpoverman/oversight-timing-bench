# Results and run artifacts

Exploratory run reports, traces, summary caches and detailed metrics live in the
**[private HF archive](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs)**.
Git keeps reusable benchmark code, focused documentation and selected reports.
The retained [200-episode report and learning curve](migration-timing-luna-200-2026-10-06/README.md)
covers the earlier fixed-workflow ASK/PLAY controller. Work-selection experiments
are archived on HF; they are not directly comparable to that controller.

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

Keep exploratory code changes and results local until explicitly selected for
sharing. Running an experiment does not imply committing or pushing it. Write
outputs under `artifacts/training-runs/<run-id>/`, which is ignored by Git. Retain
settings, source commit/hashes, scenario manifests, summary provenance, and the
original run status. Finish and audit the local bundle before archiving it on HF.
Upload to a **new** `runs/<unique-run-id>/` folder, preserve failed attempts as
separate records, and avoid overwriting an earlier run.

```bash
hf upload oversight-timing/oversight-timing-runs \
  path/to/completed-bundle runs/unique-run-id \
  --repo-type dataset
```

Check the destination is still private, scan the bundle for credentials, and verify
a download at the resulting commit. Keep exploratory reports and artifact pointers
with their HF bundle; add a report to Git only when it is explicitly selected for
sharing. Live automatic uploads are not implemented; interrupted uploads leave the
local run intact and can be retried.
