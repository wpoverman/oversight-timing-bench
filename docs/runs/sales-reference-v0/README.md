# Historical sales reference run

The original sales-only baseline run is preserved in the [private HF archive](https://huggingface.co/datasets/oversight-timing/oversight-timing-runs/tree/c292cb0d7a0cf52751c5baf9d02ed48436773a26/runs/sales-reference-v0), pinned to revision `c292cb0d7a0cf52751c5baf9d02ed48436773a26`. Its 54 generated output files include instances, snapshots, counterfactual labels, evaluation traces, plots, audits and old test logs. The original README, HANDOFF and MANIFEST are also archived as historical context, not current setup instructions.

The recorded run used 24 scenario groups (72 instances), evaluated 1,728 episodes with budgets 0/1/2, collected 2,552 checkpoints and produced 1,388 paired labels. These results use the original idealized sales reviewer and finite-budget protocol; they are not the current migration RL results.

The 57 archived source files total 73,829,588 bytes, compressed to 2,477,251 bytes. Every archive member matched its source SHA-256 before cleanup, and the uploaded archive was downloaded and verified. Source Git commit: `21571cd797718a13dd395537cda6f3d4f2fb2791`.

Use the [artifact guide](../README.md) with this report's [artifact location](artifact-location.json) for access. The archive restores its original directory layout; `source-files.json` records its member checksums. Local tests retain only a small legacy checkpoint fixture. To generate a fresh sales baseline without any hosted service:

```bash
uv run python -m oversight_bench smoke --n-groups 24 --seed 0 --no-plots --out artifacts/sales-reference
```

See [sales semantics](../../sales-reference.md) for detailed behavior, or [current training reports](../README.md) for the migration experiments. Cleanup removes generated files from the current Git tree; historical Git commits still retain them.
