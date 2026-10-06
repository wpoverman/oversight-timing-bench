# Experiment reports and private run artifacts

Training code, small fixtures, readable reports, plots, and artifact pointers live in GitHub. Full migration training traces, summary caches, manifests, detailed metrics, and audits live in the **[private HF dataset repository](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs)**. This separates code review from experiment storage. There is no W&B integration.

The initial migration preserves six report bundles exactly as recorded at Git commit `3e94ba231132d1feeb048279e4f6aadaf837fcb9`. All 82 uploaded files were downloaded at HF revision `92cdadc0e9ea9788daab89488277a9f1deb4db78` and verified with SHA-256 before removing bulk copies from this Git branch. The evidence includes 420 archived scenario records, including repeated evaluation and recovery records; this is not a count of unique training cases. See [the migration receipt](hf-migration.json).

## Reports

- [Historical sales reference](sales-reference-v0/README.md) — original sales-only outputs, archived separately with their own revision.

- [migration-timing-2026-10-05](migration-timing-2026-10-05/README.md) — [complete HF bundle](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs/tree/92cdadc0e9ea9788daab89488277a9f1deb4db78/runs/migration-timing-2026-10-05)
- [migration-timing-cost-only-2026-10-05](migration-timing-cost-only-2026-10-05/README.md) — [complete HF bundle](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs/tree/92cdadc0e9ea9788daab89488277a9f1deb4db78/runs/migration-timing-cost-only-2026-10-05)
- [migration-timing-luna-200-2026-10-06](migration-timing-luna-200-2026-10-06/README.md) — [complete HF bundle](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs/tree/92cdadc0e9ea9788daab89488277a9f1deb4db78/runs/migration-timing-luna-200-2026-10-06)
- [migration-timing-luna-2026-10-06](migration-timing-luna-2026-10-06/README.md) — [complete HF bundle](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs/tree/92cdadc0e9ea9788daab89488277a9f1deb4db78/runs/migration-timing-luna-2026-10-06)
- [migration-timing-luna-5x-2026-10-06](migration-timing-luna-5x-2026-10-06/README.md) — [complete HF bundle](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs/tree/92cdadc0e9ea9788daab89488277a9f1deb4db78/runs/migration-timing-luna-5x-2026-10-06)
- [migration-timing-play-ask-2026-10-05](migration-timing-play-ask-2026-10-05/README.md) — [complete HF bundle](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs/tree/92cdadc0e9ea9788daab89488277a9f1deb4db78/runs/migration-timing-play-ask-2026-10-05)

## Download and verify

An HF account with access to the private repository is required. Install `huggingface_hub` if needed, then authenticate locally with `hf auth login`. Tokens are not part of run settings or committed files.

```bash
hf download oversight-timing/oversight-timing-runs \
  --repo-type dataset \
  --revision 92cdadc0e9ea9788daab89488277a9f1deb4db78 \
  --local-dir artifacts/hf-runs
```

Each report has an `artifact-location.json` with its exact HF revision and directory. The remote `migration-manifest.json` includes SHA-256 checksums for every original report file. Verify a downloaded snapshot with:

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

The original report-local `artifact-checksums.json` files remain in GitHub too. Their paths now refer to the complete downloaded HF bundle, not the reduced GitHub report folder. The archived HF report text is byte-for-byte historical; relative links to code documentation may assume the old GitHub layout. Use these GitHub reports for navigation to the current code documentation.

## Checkpoints and continuation

This migration stores **Tinker checkpoint references**, not exported model weights or a standalone backup of optimizer state. Resuming still requires access to the corresponding Tinker checkpoint. For the 200-episode report, metadata is in `run/` and the compressed archive contains `run/` trajectories and `run/summaries/`. After verifying the download, extracting that archive into its report folder reconstructs the directory expected by `--resume-from`. Earlier reports may have different archive prefixes; inspect them before restoring. Keep local run directories until remote upload and verification succeed.

## Future runs

Write raw outputs outside tracked source files, preferably under `artifacts/training-runs/<run-id>/`. Retain settings, source commit/hashes, scenario manifests, summary provenance, and the original run status. Finish and audit the local bundle before publishing it. Upload to a **new** `runs/<unique-run-id>/` folder, preserve failed attempts as separate records, and avoid overwriting an earlier run.

```bash
hf upload oversight-timing/oversight-timing-runs \
  path/to/completed-bundle runs/unique-run-id \
  --repo-type dataset
```

Check the destination is still private, scan the bundle for credentials, and verify a download at the resulting commit before adding a GitHub pointer. Keep only the report, small plots, checksums and `artifact-location.json` in `docs/runs/`. Live automatic uploads are not implemented by this migration; interrupted uploads leave the local run intact and can be retried.

Previously committed artifacts still exist in older Git history. This change removes them from the current branch without rewriting shared history. The later [sales archive cleanup](sales-reference-v0/README.md) also moves the original generated sales outputs to HF; small test fixtures remain in Git.
