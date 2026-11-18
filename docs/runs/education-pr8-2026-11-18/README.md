# Education run evidence before consolidation

The 23 education experiment JSON files previously tracked under `artifacts/` are preserved in the [private Hugging Face archive](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs/tree/b8ef0afb08eb0a9beeb2404cb5148be95a836b69/runs/education-pr8-2026-11-18). Their exact source is education-v1 at `dd20b3be33b7787b09386d7bd94a756ced1d984c`. The archive contains 8,474,305 bytes of original run files; every file was downloaded and verified against its SHA-256 checksum before the tracked copies were removed.

These are historical experiments, including different reward definitions, student models, label visibility, credit horizons, and interrupted runs. They predate the consolidation fixes. Preserve those distinctions when comparing scores; this archive does not establish that the updated trainer reproduces or improves the old results. Model checkpoint references are included where recorded, but model weights and optimizer state are not exported.

## Restore locally

Authenticate with an HF account that can access the private dataset, then run:

```bash
hf download oversight-timing/oversight-timing-runs \
  runs/education-pr8-2026-11-18/education-runs.tar.gz \
  runs/education-pr8-2026-11-18/source-files.json \
  --repo-type dataset \
  --revision b8ef0afb08eb0a9beeb2404cb5148be95a836b69 \
  --local-dir artifacts/hf-education-pr8
```

`artifact-checksums.json` records the compressed bundle checksum and every original member checksum. The remote `source-files.json` records the same member checksums. After checking the bundle checksum, extract the tarball from the repository root to restore the original `artifacts/education-*.json` paths. The underlying problem data remains packaged with the source; see its [provenance and limitations](../../../oversight_bench/education/data/README.md).
