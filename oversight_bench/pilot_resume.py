"""Validate a completed parent run before restoring its optimizer and curriculum."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

COMPATIBLE_FIELDS = (
    "model",
    "rank",
    "seed",
    "batch_size",
    "learning_rate",
    "actions",
    "ask_budget",
    "oversight_regime",
    "thinking",
    "training_temperature",
    "evaluation_temperature",
    "max_output_tokens",
    "timing_version",
    "eval_episodes_per_checkpoint",
)
ADAPTER_FIELDS = ("version", "mode", "model", "summary_settings_sha256", "controller_instructions")


def load_resume(parent, expected_settings):
    root = Path(parent)
    paths = {name: root / (name + ".json") for name in ("settings", "summary", "private_manifest")}
    settings, report, manifest = (json.loads(paths[name].read_text()) for name in paths)
    if report.get("status") != "success" or report.get("session_closed") is not True:
        raise ValueError("Continuation requires a successful, closed parent run")
    for field in COMPATIBLE_FIELDS:
        if settings.get(field) != expected_settings.get(field):
            raise ValueError(f"Continuation settings differ: {field}")
    for field in ADAPTER_FIELDS:
        if settings["observation_adapter"].get(field) != expected_settings[
            "observation_adapter"
        ].get(field):
            raise ValueError(f"Continuation observation settings differ: {field}")
    # Runner/CLI/cache plumbing can evolve; task dynamics and public projection must not.
    for name, digest in settings["sources_sha256"].items():
        if name not in (
            "migration_pilot.py",
            "__main__.py",
            "observation_adapter.py",
            "pilot_resume.py",
        ):
            if expected_settings["sources_sha256"].get(name) != digest:
                raise ValueError(f"Continuation task/projection source changed: {name}")
    rows = report["phases"]["train"]["episodes"]
    updates = report["updates"]
    if (
        len(rows) != settings["train_episodes"]
        or len(updates) != report["optimizer_steps"]
        or not updates
    ):
        raise ValueError("Parent run does not contain all expected training episodes/updates")
    by_id = {row["id"]: row for row in rows}
    update_ids = [eid for update in updates for eid in update["episodes"]]
    if len(by_id) != len(rows) or len(update_ids) != len(rows) or set(update_ids) != set(by_id):
        raise ValueError("Parent training episode/update provenance is inconsistent")
    baseline = report.get("initial_baseline", 0.0)
    for update in updates:
        if not math.isclose(baseline, update["baseline"], abs_tol=1e-10):
            raise ValueError("Parent EMA baseline provenance is inconsistent")
        baseline = 0.9 * baseline + 0.1 * sum(
            by_id[eid]["metrics"]["utility"] for eid in update["episodes"]
        ) / len(update["episodes"])
    if not math.isfinite(baseline) or not math.isclose(
        report.get("final_baseline", baseline), baseline, abs_tol=1e-10
    ):
        raise ValueError("Parent final EMA baseline is invalid")
    checkpoint = report["checkpoints"].get("final_training_state", "")
    if not checkpoint.startswith("tinker://") or "/weights/" not in checkpoint:
        raise ValueError("Parent has no resumable optimizer checkpoint")
    prior_episodes = settings.get("prior_train_episodes", 0) + len(rows)
    prior_updates = settings.get("prior_optimizer_steps", 0) + len(updates)
    offset = settings.get("train_group_offset", 0) + len(rows) // 2
    return {
        "checkpoint": checkpoint,
        "initial_baseline": baseline,
        "prior_train_episodes": prior_episodes,
        "prior_optimizer_steps": prior_updates,
        "train_group_offset": offset,
        "parent_artifact_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
        },
        "manifest": manifest,
    }
